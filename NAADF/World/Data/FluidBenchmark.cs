using System;
using System.Globalization;
using System.IO;

namespace NAADF.World.Data
{
    /*
    * Measures the active fluid mode the same way for every arm, from outside its handler: once a second it reports frames and ticks per second,
    * the wall-clock time per frame of the handler's update (simulation, GPU waits, readbacks and voxel edits) and of the engine's upload of the
    * edited chunks, and the drawn and simulated cell counts. Lines go to the console and, while a CSV file is open, to that file
    */
    public class FluidBenchmark
    {
        public bool enabled = false;
        public bool writeCsv = false;
        public string lastCsvPath { get; private set; }

        private StreamWriter csv;
        private string csvMode, measuredMode;
        private double elapsedMs, updateMs, updateMaxMs, uploadMs;
        private int frames;
        private long ticksAtStart = -1;
        private double secondsSinceStart;

        // Called once per frame after the mode's update and the chunk upload; counts gives ticks run so far, drawn and simulated cells
        public void Frame(string mode, string scene, float frameMs, double modeUpdateMs, double modeUploadMs, Func<(long ticks, int drawnCells, int simulatedCells)> counts)
        {
            if (!enabled)
            {
                Stop();
                return;
            }

            if (mode != measuredMode)
            {
                Stop();
                measuredMode = mode;
            }

            if (writeCsv && (csv == null || csvMode != mode))
                OpenCsv(mode, scene);
            else if (!writeCsv)
                CloseCsv();

            if (ticksAtStart < 0)
                ticksAtStart = counts().ticks;

            elapsedMs += frameMs;
            updateMs += modeUpdateMs;
            uploadMs += modeUploadMs;
            updateMaxMs = Math.Max(updateMaxMs, modeUpdateMs);
            frames++;
            if (elapsedMs < 1000.0)
                return;

            (long ticks, int drawnCells, int simulatedCells) = counts();
            double seconds = elapsedMs / 1000.0;
            secondsSinceStart += seconds;
            double fps = frames / seconds;
            double ticksPerSecond = (ticks - ticksAtStart) / seconds;
            Console.WriteLine($"Benchmark {mode} ({scene}): {fps:F1} fps, {ticksPerSecond:F1} ticks/s | fluid update ms/frame avg {updateMs / frames:F2} max {updateMaxMs:F2} | chunk upload ms/frame {uploadMs / frames:F2} | drawn {drawnCells} simulated {simulatedCells}");
            csv?.WriteLine(string.Join(",", (secondsSinceStart).ToString("F2", CultureInfo.InvariantCulture), fps.ToString("F2", CultureInfo.InvariantCulture),
                ticksPerSecond.ToString("F2", CultureInfo.InvariantCulture), (updateMs / frames).ToString("F3", CultureInfo.InvariantCulture),
                updateMaxMs.ToString("F3", CultureInfo.InvariantCulture), (uploadMs / frames).ToString("F3", CultureInfo.InvariantCulture), drawnCells, simulatedCells));
            csv?.Flush();

            elapsedMs = updateMs = updateMaxMs = uploadMs = 0;
            frames = 0;
            ticksAtStart = ticks;
        }

        // Ends the current measurement, called when no fluid mode runs or logging is switched off
        public void Stop()
        {
            CloseCsv();
            elapsedMs = updateMs = updateMaxMs = uploadMs = 0;
            frames = 0;
            ticksAtStart = -1;
            secondsSinceStart = 0;
            measuredMode = null;
        }

        private void OpenCsv(string mode, string scene)
        {
            CloseCsv();
            Directory.CreateDirectory("benchmarks");
            lastCsvPath = Path.GetFullPath(Path.Combine("benchmarks", $"{scene}_{mode}_{DateTime.Now:yyyyMMdd_HHmmss}.csv"));
            csv = new StreamWriter(lastCsvPath);
            csv.WriteLine("seconds,fps,ticks_per_second,update_ms_avg,update_ms_max,upload_ms_avg,drawn_cells,simulated_cells");
            csvMode = mode;
            secondsSinceStart = 0;
            Console.WriteLine($"Benchmark: writing {lastCsvPath}");
        }

        private void CloseCsv()
        {
            csv?.Dispose();
            csv = null;
            csvMode = null;
        }
    }
}
