"""Checks for the real Windows memory monitor, without model loading."""
import os
import time
import unittest

from tools.measure_study_memory import Monitor, memory


@unittest.skipUnless(os.name == 'nt', 'Windows memory accounting only')
class MemoryTests(unittest.TestCase):
    def test_os_working_set_is_bounded_by_lifetime_high_water(self):
        current = memory()
        self.assertGreater(current['rss_bytes'], 0)
        self.assertGreaterEqual(current['os_lifetime_peak_rss_bytes'], current['rss_bytes'])

    def test_phase_samples_cover_endpoints_and_thread_stops(self):
        monitor = Monitor(.005)
        monitor.thread.start()
        monitor.begin('setup')
        allocation = bytearray(2 * 1024 * 1024)
        time.sleep(.03)
        monitor.end()
        monitor.begin('queries')
        allocation[0] = 1
        time.sleep(.02)
        monitor.end()
        monitor.stop_event.set()
        monitor.thread.join(timeout=1)
        self.assertFalse(monitor.thread.is_alive())
        for phase in ('setup', 'queries'):
            record = monitor.phases[phase]
            self.assertGreaterEqual(record['samples'], 2)
            self.assertGreaterEqual(record['sampled_peak_rss_bytes'], record['start']['rss_bytes'])
            self.assertGreaterEqual(record['sampled_peak_rss_bytes'], record['end']['rss_bytes'])
            self.assertGreater(record['seconds'], 0)


if __name__ == '__main__':
    unittest.main()
