using Microsoft.Xna.Framework;
using Microsoft.Xna.Framework.Graphics;
using NAADF.Common;
using System;

namespace NAADF.World.Data
{
    /*
    * The reference thesis's dense Eulerian GPU simulation running its waterfall scene Buffers, 
    * kernel order and buffer swaps follow the reference one to one, including its per-tick constants,
    * its box obstacles (fluid inside them is deleted every tick) and its never-written outer cell layer
    * Domain boundaries are off in the reference scene, so their kernels are not part of the tick
    */
    public class DenseWaterfall : IDisposable
    {
        private readonly GraphicsDevice device;
        private readonly Effect effect;
        private readonly Random random;

        public readonly int size;
        public readonly int cellCount;
        public readonly int drawWordCount;
        private readonly int groups;

        private StructuredBuffer velocityBuffer, prevVelocityBuffer;
        private StructuredBuffer densityBuffer, prevDensityBuffer;
        private StructuredBuffer presureBuffer, prevPresureBuffer;
        private StructuredBuffer copyFloatBuffer, copyFloat3Buffer;
        private StructuredBuffer obstaclesBuffer, densitySourcesBuffer, velocitySourcesBuffer;
        private StructuredBuffer minBoundsAABBBuffer, maxBoundsAABBBuffer;
        private StructuredBuffer drawBandsBuffer;

        public long ticks { get; private set; }

        public DenseWaterfall(GraphicsDevice device, Effect effect, int seed = 0)
        {
            this.device = device;
            this.effect = effect;
            random = new Random(seed);

            size = WaterfallScene.DomainSize;
            cellCount = size * size * size;
            drawWordCount = (cellCount + 3) / 4;
            groups = (size + 7) / 8;

            velocityBuffer = VectorBuffer();
            prevVelocityBuffer = VectorBuffer();
            densityBuffer = ScalarBuffer();
            prevDensityBuffer = ScalarBuffer();
            presureBuffer = VectorBuffer();
            prevPresureBuffer = VectorBuffer();
            copyFloatBuffer = ScalarBuffer();
            copyFloat3Buffer = VectorBuffer();
            drawBandsBuffer = new StructuredBuffer(device, typeof(uint), drawWordCount, BufferUsage.None, ShaderAccess.ReadWrite);

            uint[] obstacles = new uint[cellCount];
            uint[] densitySources = new uint[cellCount];
            Vector4[] velocitySources = new Vector4[cellCount];
            for (int z = 0; z < size; z++)
                for (int y = 0; y < size; y++)
                    for (int x = 0; x < size; x++)
                    {
                        int index = Index(x, y, z);
                        obstacles[index] = (uint)WaterfallScene.ObstacleAt(x, y, z);
                        for (int i = 0; i < WaterfallScene.DensitySourceMin.Length; i++)
                            if (WaterfallScene.Contains(WaterfallScene.DensitySourceMin[i], WaterfallScene.DensitySourceMax[i], x, y, z))
                                densitySources[index] = 1;
                        for (int i = 0; i < WaterfallScene.VelocitySourceMin.Length; i++)
                            if (WaterfallScene.Contains(WaterfallScene.VelocitySourceMin[i], WaterfallScene.VelocitySourceMax[i], x, y, z))
                                velocitySources[index] += new Vector4(WaterfallScene.VelocitySourceForce[i], 0);
                    }

            obstaclesBuffer = new StructuredBuffer(device, typeof(uint), cellCount, BufferUsage.None, ShaderAccess.Read);
            obstaclesBuffer.SetData(obstacles);
            densitySourcesBuffer = new StructuredBuffer(device, typeof(uint), cellCount, BufferUsage.None, ShaderAccess.Read);
            densitySourcesBuffer.SetData(densitySources);
            velocitySourcesBuffer = new StructuredBuffer(device, typeof(Vector4), cellCount, BufferUsage.None, ShaderAccess.Read);
            velocitySourcesBuffer.SetData(velocitySources);

            int boxes = WaterfallScene.ObstacleMin.Length;
            Vector4[] minBounds = new Vector4[boxes], maxBounds = new Vector4[boxes];
            for (int i = 0; i < boxes; i++)
            {
                Point3 min = WaterfallScene.ObstacleMin[i], max = WaterfallScene.ObstacleMax[i];
                minBounds[i] = new Vector4(min.X, min.Y, min.Z, 0);
                maxBounds[i] = new Vector4(max.X, max.Y, max.Z, 0);
            }
            minBoundsAABBBuffer = new StructuredBuffer(device, typeof(Vector4), boxes, BufferUsage.None, ShaderAccess.Read);
            minBoundsAABBBuffer.SetData(minBounds);
            maxBoundsAABBBuffer = new StructuredBuffer(device, typeof(Vector4), boxes, BufferUsage.None, ShaderAccess.Read);
            maxBoundsAABBBuffer.SetData(maxBounds);

            effect.Parameters["numVoxelsPerAxis"].SetValue(size);
            effect.Parameters["deltaTime"].SetValue(WaterfallScene.TimeStep);
            effect.Parameters["gravityForce"].SetValue(WaterfallScene.Gravity);
            effect.Parameters["gridCellSize"].SetValue(WaterfallScene.GridCellSize);
            effect.Parameters["maxDensity"].SetValue(WaterfallScene.SourceDensityTo);
            effect.Parameters["alphaScale"].SetValue(WaterfallScene.AlphaScale);
            effect.Parameters["insideVoxelThreshold"].SetValue(WaterfallScene.InsideVoxelThreshold);
            effect.Parameters["drawWordCount"].SetValue((uint)drawWordCount);
        }

        public int Index(int x, int y, int z)
        {
            return z * size * size + y * size + x;
        }

        private StructuredBuffer VectorBuffer()
        {
            StructuredBuffer buffer = new StructuredBuffer(device, typeof(Vector4), cellCount, BufferUsage.None, ShaderAccess.ReadWrite);
            buffer.SetData(new Vector4[cellCount]);
            return buffer;
        }

        private StructuredBuffer ScalarBuffer()
        {
            StructuredBuffer buffer = new StructuredBuffer(device, typeof(float), cellCount, BufferUsage.None, ShaderAccess.ReadWrite);
            buffer.SetData(new float[cellCount]);
            return buffer;
        }

        private void Bind(string name, StructuredBuffer buffer)
        {
            effect.Parameters[name].SetValue(buffer);
        }

        private void Run(string pass)
        {
            effect.Techniques[0].Passes[pass].ApplyCompute();
            device.DispatchCompute(groups, groups, groups);
        }

        private static void Swap(ref StructuredBuffer a, ref StructuredBuffer b)
        {
            (a, b) = (b, a);
        }

        // One reference simulation step; the result is in the prev* buffers
        public void Step()
        {
            float dt = WaterfallScene.TimeStep;

            Bind("obstacleIndices", obstaclesBuffer);
            Bind("minBoundsAABB", minBoundsAABBBuffer);
            Bind("maxBoundsAABB", maxBoundsAABBBuffer);

            // Velocity self-advection
            Bind("srcVector", prevVelocityBuffer);
            Bind("dstVector", velocityBuffer);
            Run("AdvectVelocity");
            Swap(ref prevVelocityBuffer, ref velocityBuffer);

            // Density advection along the velocity from before the self-advection (now in velocityBuffer)
            Bind("rhsVector", velocityBuffer);
            Bind("srcScalar", prevDensityBuffer);
            Bind("dstScalar", densityBuffer);
            Run("AdvectDensity");
            Swap(ref prevDensityBuffer, ref densityBuffer);

            // Velocity sources and gravity
            Bind("velocitySources", velocitySourcesBuffer);
            Bind("srcVector", prevVelocityBuffer);
            Bind("dstVector", velocityBuffer);
            Run("Force");
            Swap(ref prevVelocityBuffer, ref velocityBuffer);

            // Density sources
            float sourceDensity = WaterfallScene.SourceDensityFrom + (float)random.NextDouble() * (WaterfallScene.SourceDensityTo - WaterfallScene.SourceDensityFrom);
            effect.Parameters["additionalForce"].SetValue(sourceDensity);
            Bind("densitySources", densitySourcesBuffer);
            Bind("srcScalar", prevDensityBuffer);
            Bind("dstScalar", densityBuffer);
            Run("DensityForce");
            Swap(ref prevDensityBuffer, ref densityBuffer);

            // Velocity diffusion
            Bind("srcVector", prevVelocityBuffer);
            Bind("dstVector", copyFloat3Buffer);
            Run("CopyVector");

            float alpha = WaterfallScene.GridCellSize * WaterfallScene.GridCellSize / (WaterfallScene.Viscosity * dt);
            effect.Parameters["alpha"].SetValue(alpha);
            effect.Parameters["beta"].SetValue(alpha + 6f);
            effect.Parameters["isVelocityDiffuse"].SetValue(1u);
            Bind("rhsVector", copyFloat3Buffer);
            for (int i = 0; i < WaterfallScene.JacobiSteps; i++)
            {
                Bind("srcVector", prevVelocityBuffer);
                Bind("dstVector", velocityBuffer);
                Run("PoissonSolver");
                Swap(ref prevVelocityBuffer, ref velocityBuffer);
            }

            // Density diffusion
            Bind("srcScalar", prevDensityBuffer);
            Bind("dstScalar", copyFloatBuffer);
            Run("CopyScalar");

            alpha = 1f / (WaterfallScene.Diffuse * dt);
            effect.Parameters["alpha"].SetValue(alpha);
            effect.Parameters["beta"].SetValue(alpha + 6f);
            Bind("rhsScalar", copyFloatBuffer);
            for (int i = 0; i < WaterfallScene.JacobiSteps; i++)
            {
                Bind("srcScalar", prevDensityBuffer);
                Bind("dstScalar", densityBuffer);
                Run("DensityPoissonSolver");
                Swap(ref prevDensityBuffer, ref densityBuffer);
            }

            // Obstacles delete velocity and density inside them
            Bind("dstVector", prevVelocityBuffer);
            Bind("dstScalar", prevDensityBuffer);
            Run("ObstacleBoundary");

            // Projection: div(W) into velocityBuffer, Jacobi pressure solve, then U = W - grad(P)
            Bind("srcVector", prevVelocityBuffer);
            Bind("dstVector", velocityBuffer);
            Run("Divergence");

            effect.Parameters["alpha"].SetValue(-WaterfallScene.GridCellSize * WaterfallScene.GridCellSize);
            effect.Parameters["beta"].SetValue(6f);
            effect.Parameters["isVelocityDiffuse"].SetValue(0u);
            Bind("rhsVector", velocityBuffer);
            for (int i = 0; i < WaterfallScene.JacobiSteps; i++)
            {
                Bind("srcVector", prevPresureBuffer);
                Bind("dstVector", presureBuffer);
                Run("PoissonSolver");
                Swap(ref prevPresureBuffer, ref presureBuffer);
            }

            Bind("srcVector", prevPresureBuffer);
            Bind("dstVector", presureBuffer);
            Run("Gradient");

            Bind("srcVector", prevVelocityBuffer);
            Bind("rhsVector", presureBuffer);
            Bind("dstVector", velocityBuffer);
            Run("Subtract");
            Swap(ref prevVelocityBuffer, ref velocityBuffer);

            ticks++;
        }

        // Per cell colour band (see buildDrawBands), 4 cells per word, one byte each in cell index order
        public void ReadDrawBands(uint[] packed)
        {
            Bind("obstacleIndices", obstaclesBuffer);
            Bind("srcScalar", prevDensityBuffer);
            Bind("drawBands", drawBandsBuffer);
            effect.Techniques[0].Passes["BuildDrawBands"].ApplyCompute();
            device.DispatchCompute((drawWordCount + 63) / 64, 1, 1);
            drawBandsBuffer.GetData(packed);
        }

        public void ReadDensity(float[] density)
        {
            prevDensityBuffer.GetData(density);
        }

        public void ReadVelocity(Vector4[] velocity)
        {
            prevVelocityBuffer.GetData(velocity);
        }

        public void Dispose()
        {
            velocityBuffer?.Dispose();
            prevVelocityBuffer?.Dispose();
            densityBuffer?.Dispose();
            prevDensityBuffer?.Dispose();
            presureBuffer?.Dispose();
            prevPresureBuffer?.Dispose();
            copyFloatBuffer?.Dispose();
            copyFloat3Buffer?.Dispose();
            obstaclesBuffer?.Dispose();
            densitySourcesBuffer?.Dispose();
            velocitySourcesBuffer?.Dispose();
            minBoundsAABBBuffer?.Dispose();
            maxBoundsAABBBuffer?.Dispose();
            drawBandsBuffer?.Dispose();
        }
    }
}
