import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from .data_cleaning import create_sequence
    from .deep_ar_class import DeepARLSTM
    from .main import predict, save_forecasts, train_model
else:
    from data_cleaning import create_sequence
    from deep_ar_class import DeepARLSTM
    from main import predict, save_forecasts, train_model


class DeepARTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.data = pd.DataFrame(
            {"a": np.arange(12), "b": np.arange(12) * 2},
            index=pd.period_range("2020-01", periods=12, freq="M"),
        )
        self.sequence = create_sequence(self.data, 8, 3, 2)

    def test_alignment_and_no_future_lag_leakage(self):
        x_train, x_test, y_train, y_test, v_train, v_test, _, _ = self.sequence
        torch.testing.assert_close(x_train[0, :, 0] * v_train[0, 0, 0], torch.arange(4).float())
        torch.testing.assert_close(y_train[0, :, 0], torch.arange(1, 5).float())
        torch.testing.assert_close(x_test[0, :3, 0] * v_test[0, 0, 0], torch.arange(5, 8).float())
        self.assertEqual(x_test[0, 3, 0].item(), 0)
        torch.testing.assert_close(y_test[0, :, 0], torch.tensor([8., 9.]))
        changed = self.data.copy()
        changed.iloc[8:, :] += 100
        changed_sequence = create_sequence(changed, 8, 3, 2)
        torch.testing.assert_close(x_test, changed_sequence[1])
        torch.testing.assert_close(v_test, changed_sequence[5])

    def test_distribution_mean_and_scale(self):
        model = DeepARLSTM(5, 1, 4, 1, 2, 1)
        x, v, emb = self.sequence[1], self.sequence[5], self.sequence[7]
        dist, _ = model(x, v, emb)
        unscaled, _ = model(x, None, emb)
        torch.testing.assert_close(dist.mean, unscaled.mean * v)
        self.assertTrue(torch.isfinite(dist.log_prob(torch.ones_like(dist.mean))).all())
        self.assertTrue((dist.mean > 0).all())
        model = DeepARLSTM(5, 1, 4, 1, 2, 1, distribution="normal")
        unscaled, _ = model(x, None, emb)
        scaled, _ = model(x, v, emb)
        torch.testing.assert_close(scaled.mean, unscaled.mean * v)
        torch.testing.assert_close(scaled.stddev, unscaled.stddev * v)

    def test_prediction_feeds_samples_back_per_step(self):
        class DeterministicModel(torch.nn.Module):
            def forward(self, x, v, emb, h=None, c=None):
                class Result:
                    def sample(self):
                        return x[:, :, :1] * v + 1

                if h is None:
                    h = c = torch.zeros(1, x.size(0), 1)
                return Result(), (h, c)

        _, x, _, y, _, v, _, emb = self.sequence
        x[:, 3, 0] = 999  # A placeholder must never be used as a decoder lag.
        loader = DataLoader(TensorDataset(x, y, v, emb), batch_size=2)
        samples = predict(DeterministicModel(), loader, 3, 2, 3)
        expected = torch.tensor([[[8., 9.]] * 3, [[15., 16.]] * 3])
        torch.testing.assert_close(samples, expected)

    def test_train_predict_and_save(self):
        x_train, x_test, y_train, y_test, v_train, v_test, emb_train, emb_test = self.sequence
        model = DeepARLSTM(5, 1, 4, 1, 2, 1)
        train = DataLoader(TensorDataset(x_train, y_train, v_train, emb_train), batch_size=3)
        test = DataLoader(TensorDataset(x_test, y_test, v_test, emb_test), batch_size=1)
        self.assertTrue(np.isfinite(train_model(model, train, max_epochs=2, patience=2)))
        samples = predict(model, test, 3, 2, 20)
        self.assertEqual(tuple(samples.shape), (2, 20, 2))
        self.assertTrue(torch.isfinite(samples).all())
        self.assertTrue((samples >= 0).all())
        with tempfile.TemporaryDirectory() as output:
            frame = save_forecasts(self.data, samples, 8, output, plot_item=1)
            self.assertEqual(len(frame), 4)
            self.assertEqual(frame["month"].tolist(), ["2020-09", "2020-10"] * 2)
            self.assertTrue((Path(output) / "forecast.png").is_file())
            self.assertTrue((Path(output) / "forecast.csv").is_file())
            self.assertTrue((frame["p10"] <= frame["p90"]).all())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            create_sequence(self.data, 11, 3, 2)
        with self.assertRaises(ValueError):
            create_sequence(self.data - 1, 8, 3, 2)
        with self.assertRaises(ValueError):
            DeepARLSTM(5, 1, 4, 1, 2, 1, bidirectional=True)


if __name__ == "__main__":
    unittest.main()
