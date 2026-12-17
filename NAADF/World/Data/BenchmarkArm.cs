namespace NAADF.World.Data
{
    // Names this branch's arm in benchmark results and sets the handler up the same way as the other arms
    public static class BenchmarkArm
    {
        public static string Name => "dictionary-cpu";

        public static void Prepare(SparseFluidHandler handler)
        {
        }
    }
}
