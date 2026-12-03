from src.ml.congestion_model import HospitalCongestionPredictor
from src.ml.generate_training import generate_dataset


def test_ml_training_and_prediction_bounds():
    df = generate_dataset(n_scenarios=6, duration_minutes=720)
    model = HospitalCongestionPredictor()
    model.fit(df)

    pred_util, pred_prob = model.predict(df.head(20))
    assert len(pred_util) == 20
    assert (pred_util >= 0.0).all() and (pred_util <= 100.0).all()
    assert (pred_prob >= 0.0).all() and (pred_prob <= 1.0).all()