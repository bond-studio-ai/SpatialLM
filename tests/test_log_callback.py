import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from spatiallm.tuner.framework.callbacks import LogCallback, LogMode, TRAINER_LOG


class LogCallbackTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.args = SimpleNamespace(should_save=True, output_dir=directory.name)
        self.state = SimpleNamespace(max_steps=19)
        self.control = SimpleNamespace()
        self.log = LogCallback()
        self.context = self.args, self.state, self.control

    def predict(self, length):
        for _ in range(5):
            self.log.on_prediction_step(*self.context, eval_dataloader=range(length))

    def read_steps(self):
        path = Path(self.args.output_dir, TRAINER_LOG)
        return [
            (row["current_steps"], row["total_steps"])
            for row in map(json.loads, path.read_text().splitlines())
        ]

    def test_repeated_predictions_drain_and_restart(self):
        for length in (7, 13):
            self.predict(length)
            self.log.on_predict(*self.context)
            self.assertIsNone(self.log.thread_pool)
            self.assertEqual(self.log.mode, LogMode.IDLE)
            self.assertEqual((self.log.cur_steps, self.log.max_steps), (0, 0))
        self.assertEqual(self.read_steps(), [(5, 7), (5, 13)])

    def test_nested_evaluation_preserves_training_until_train_end(self):
        self.log.on_train_begin(*self.context)
        pool = self.log.thread_pool
        self.predict(5)
        self.log.on_evaluate(*self.context)
        self.log.on_predict(*self.context)
        self.assertIsNotNone(pool)
        self.assertIs(self.log.thread_pool, pool)
        self.assertEqual(self.log.mode, LogMode.TRAINING)
        self.assertEqual(self.log.max_steps, 19)
        self.state.log_history = [{"loss": 0.5}]
        self.state.global_step = 3
        self.state.num_input_tokens_seen = 0
        self.log.on_log(*self.context)
        self.log.on_train_end(*self.context)
        self.predict(9)
        self.log.on_evaluate(*self.context)
        self.assertEqual(self.read_steps(), [(3, 19), (5, 9)])

    def test_abort_flushes_and_does_not_poison_reuse(self):
        self.predict(6)
        self.log._set_abort(None, None)
        with self.assertRaises(SystemExit):
            self.predict(6)
        self.assertIsNone(self.log.thread_pool)
        self.predict(10)
        self.log.on_predict(*self.context)
        self.assertEqual(self.read_steps(), [(5, 6), (5, 10)])

    def test_non_saving_training_still_owns_nested_evaluation(self):
        self.args.should_save = False
        self.log.on_train_begin(*self.context)
        self.log._set_abort(None, None)
        self.log.on_step_end(*self.context)
        self.assertTrue(self.control.should_training_stop)
        self.predict(8)
        self.assertIsNone(self.log.thread_pool)
        self.log.on_train_end(*self.context)
        self.assertFalse(self.log.aborted)
        self.assertEqual(self.log.mode, LogMode.IDLE)
