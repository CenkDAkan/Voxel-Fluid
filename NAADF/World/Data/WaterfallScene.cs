using Microsoft.Xna.Framework;
using NAADF.Common;
using System.Collections.Generic;

namespace NAADF.World.Data
{
    /*
    * The reference thesis's waterfall scene: a 120^3 domain with a channel along +Z between two banks, 
    ending in a cliff at z = 70. All coordinates are domain cells, bounds inclusive, domain cell (0, 0, 0) sits at world voxel Origin
    */
    public static class WaterfallScene
    {
        public const int DomainSize = 120;

        public static readonly Point3 Origin = new Point3(1988, 0, 1988);

        public static readonly Point3[] ObstacleMin = { new Point3(1, 1, 1), new Point3(51, 1, 1), new Point3(71, 1, 1) };
        public static readonly Point3[] ObstacleMax = { new Point3(50, 55, 70), new Point3(70, 50, 70), new Point3(119, 55, 70) };

        public static readonly Point3[] DensitySourceMin = { new Point3(51, 51, 1), new Point3(51, 51, 15), new Point3(51, 51, 40) };
        public static readonly Point3[] DensitySourceMax = { new Point3(70, 51, 10), new Point3(70, 51, 20), new Point3(70, 51, 50) };
        public const float SourceDensityFrom = 1200f;
        public const float SourceDensityTo = 1500f;

        public static readonly Point3[] VelocitySourceMin = { new Point3(1, 1, 1), new Point3(40, 50, 75) };
        public static readonly Point3[] VelocitySourceMax = { new Point3(119, 55, 70), new Point3(80, 55, 90) };
        public static readonly Vector3[] VelocitySourceForce = { new Vector3(0, 0, 10), new Vector3(0, -100, 0) };

        public const float TimeStep = 0.005f;
        public const float Viscosity = 0.07f;
        public const float Diffuse = 0.097f;
        public static readonly Vector3 Gravity = new Vector3(0, -0.3f, 0);
        public const float GridCellSize = 1f;
        public const int JacobiSteps = 40;

        // Rendering: a cell is drawn when (density / SourceDensityTo, clamped to 1) * AlphaScale exceeds InsideVoxelThreshold
        public const float AlphaScale = 25f;
        public const float InsideVoxelThreshold = 0.195f;

        // Reference camera (position and view direction, in domain cells)
        public static readonly Vector3 CameraPosition = new Vector3(185, 110, 35);
        public static readonly Vector3 CameraDirection = new Vector3(-0.853f, -0.5f, 0.15f);

        // Cells above the reference's channel push box the sparse push also covers
        public const int PushHeadroom = 8;

        // The reference's channel push (velocity source box 0) as a push region in world cells, reaching PushHeadroom cells higher
        // so water standing over the banks is driven along too
        public static void AddChannelPush(List<SparseFluidSolver.PushRegion> regions, float acceleration, float maxSpeed)
        {
            regions.Add(new SparseFluidSolver.PushRegion
            {
                min = Origin + VelocitySourceMin[0],
                max = Origin + VelocitySourceMax[0] + new Point3(0, PushHeadroom, 0),
                acceleration = new Vector3(0f, 0f, acceleration),
                maxSpeed = maxSpeed,
            });
        }

        // Sparse Eulerian inflow: the density source strips, held full and moving along the channel (+Z) at speed voxels/s
        public static void AddInflowSources(List<SparseFluidSolver.Source> sources, float speed)
        {
            for (int i = 0; i < DensitySourceMin.Length; i++)
            {
                Point3 min = DensitySourceMin[i], max = DensitySourceMax[i];
                for (int z = min.Z; z <= max.Z; z++)
                    for (int y = min.Y; y <= max.Y; y++)
                        for (int x = min.X; x <= max.X; x++)
                            sources.Add(new SparseFluidSolver.Source { cell = Origin + new Point3(x, y, z), velocity = new Vector3(0, 0, speed) });
            }
        }

        // 1-based index of the obstacle box covering the cell (the last listed box wins), 0 if none
        public static int ObstacleAt(int x, int y, int z)
        {
            int index = 0;
            for (int i = 0; i < ObstacleMin.Length; i++)
                if (Contains(ObstacleMin[i], ObstacleMax[i], x, y, z))
                    index = i + 1;
            return index;
        }

        public static bool Contains(Point3 min, Point3 max, int x, int y, int z)
        {
            return x >= min.X && x <= max.X && y >= min.Y && y <= max.Y && z >= min.Z && z <= max.Z;
        }
    }
}
