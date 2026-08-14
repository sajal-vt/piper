import unittest

from piper.migration_scheduler import MigrationSchedulerState


class MigrationSchedulerTests(unittest.TestCase):
    def make_scheduler(self):
        return MigrationSchedulerState(
            threshold=0.2,
            hysteresis_ratio=0.5,
            min_steps_between_events=4,
        )

    def test_trigger_disarms_until_low_watermark(self):
        scheduler = self.make_scheduler()
        decision = scheduler.evaluate(step=1, imbalance=0.3)
        self.assertTrue(decision.should_plan)
        self.assertFalse(decision.armed_after)
        scheduler.apply_decision(
            step=1,
            armed_after=decision.armed_after,
            event_happened=True,
            bytes_transferred=128,
            migration_ms=1.25,
        )

        blocked = scheduler.evaluate(step=2, imbalance=0.4)
        self.assertFalse(blocked.should_plan)
        self.assertEqual(blocked.reason, "hysteresis_not_rearmed")
        rearmed = scheduler.evaluate(step=3, imbalance=0.1)
        self.assertFalse(rearmed.should_plan)
        self.assertTrue(rearmed.armed_after)
        scheduler.apply_decision(
            step=3,
            armed_after=rearmed.armed_after,
            event_happened=False,
        )

        cooldown = scheduler.evaluate(step=4, imbalance=0.3)
        self.assertFalse(cooldown.should_plan)
        self.assertEqual(cooldown.reason, "cooldown")
        self.assertTrue(scheduler.evaluate(step=5, imbalance=0.3).should_plan)

    def test_accounting_and_state_dict_round_trip(self):
        scheduler = self.make_scheduler()
        scheduler.apply_decision(
            step=7,
            armed_after=False,
            event_happened=True,
            bytes_transferred=4096,
            migration_ms=2.5,
        )
        restored = self.make_scheduler()
        restored.load_state_dict(scheduler.state_dict())
        self.assertFalse(restored.armed.item())
        self.assertEqual(restored.last_event_step.item(), 7)
        self.assertEqual(restored.event_count.item(), 1)
        self.assertEqual(restored.cumulative_bytes.item(), 4096)
        self.assertEqual(restored.cumulative_ms.item(), 2.5)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            MigrationSchedulerState(
                threshold=0.1,
                hysteresis_ratio=1.1,
                min_steps_between_events=1,
            )
        with self.assertRaises(ValueError):
            MigrationSchedulerState(
                threshold=0.1,
                hysteresis_ratio=0.5,
                min_steps_between_events=-1,
            )


if __name__ == "__main__":
    unittest.main()
