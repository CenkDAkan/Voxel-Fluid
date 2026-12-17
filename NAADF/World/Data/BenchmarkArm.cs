namespace NAADF.World.Data
{
    // Names this branch's arm in benchmark results and sets the handler up the same way as the other arms
    public static class BenchmarkArm
    {
        public static string Name => App.worldHandler.worldData.sparseFluidHandler.gpuEnabled ? "current-gpu" : "current-cpu";

        public static void Prepare(SparseFluidHandler handler)
        {
            handler.emitterNozzleRadius = 1;
        }
    }
}
