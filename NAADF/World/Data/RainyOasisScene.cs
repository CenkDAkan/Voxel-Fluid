using Microsoft.Xna.Framework;
using NAADF.Common;
using System;

namespace NAADF.World.Data
{
    /*
    * The oasis under an overcast sky: a deck of clouds with flat dark bases above the terrain, rain falling from just below
    * the cloud base over the whole oasis model, and a dimmed, greyer sun. All coordinates are world voxels, bounds inclusive
    */
    public static class RainyOasisScene
    {
        public static readonly Point3 RainMin = new Point3(0, 0, 0);
        public static readonly Point3 RainMax = new Point3(1032, 0, 1081);

        public static readonly Point3 CloudMin = new Point3(0, 0, 0);
        public static readonly Point3 CloudMax = new Point3(2079, 0, 2175);

        public const int CloudBaseY = 400;
        public const int CloudBaseLayers = 4;
        public const int CloudMinThickness = 6;
        public const int CloudMaxThickness = 40;
        public const float CloudNoiseScale = 160f;
        public const float CloudThreshold = 0.40f;

        public const float DropsPerSecond = 60f;
        public const int DropSize = 3;
        public const float DropSpeed = 20f;
        public const int DropHeightAboveGround = 0;
        public const float VelocityDampingPerSecond = 0.9f;

        public const float SunIntensity = 3f;
        public static readonly Vector3 SunColor = new Vector3(0.78f, 0.82f, 0.9f);

        public static readonly Vector3 CameraPosition = new Vector3(500, 200, 40);
        public static readonly Vector3 CameraDirection = new Vector3(0.3f, 0.25f, 1f);

        public static int RainTopY => CloudBaseY - 2;

        public static int CloudThickness(int x, int z)
        {
            if (x < CloudMin.X || x > CloudMax.X || z < CloudMin.Z || z > CloudMax.Z)
                return 0;
            float n = Fbm(x / CloudNoiseScale, z / CloudNoiseScale);
            if (n <= CloudThreshold)
                return 0;
            float k = Math.Clamp((n - CloudThreshold) / (1f - CloudThreshold) * 3f, 0f, 1f);
            k = k * k * (3f - 2f * k);
            return CloudMinThickness + (int)MathF.Round((CloudMaxThickness - CloudMinThickness) * k);
        }

        private static float Fbm(float x, float z)
        {
            float sum = 0f, amplitude = 1f, total = 0f, frequency = 1f;
            for (int octave = 0; octave < 4; octave++)
            {
                sum += amplitude * ValueNoise(x * frequency + octave * 17.3f, z * frequency - octave * 31.7f);
                total += amplitude;
                amplitude *= 0.5f;
                frequency *= 2f;
            }
            return sum / total;
        }

        private static float ValueNoise(float x, float z)
        {
            int ix = (int)MathF.Floor(x), iz = (int)MathF.Floor(z);
            float fx = x - ix, fz = z - iz;
            fx = fx * fx * (3f - 2f * fx);
            fz = fz * fz * (3f - 2f * fz);
            float a = Hash(ix, iz), b = Hash(ix + 1, iz), c = Hash(ix, iz + 1), d = Hash(ix + 1, iz + 1);
            return (a + (b - a) * fx) * (1f - fz) + (c + (d - c) * fx) * fz;
        }

        private static float Hash(int x, int z)
        {
            uint h = unchecked((uint)x * 374761393u + (uint)z * 668265263u);
            h = unchecked((h ^ (h >> 13)) * 1274126177u);
            h ^= h >> 16;
            return (h & 0xFFFFFF) / 16777215f;
        }
    }
}
