
import numpy as np
import pytest

from ml_from_scratch.supervised_learning.regression.linear_regression.components.metrics import mean_squared_error,mean_absolute_error,root_mean_squared_error,r2_score


# TEST 1: Actual and predicted values are identical
def test_identical_values():

    y = np.array([10, 20])
    y_pred = np.array([10, 20])

    assert mean_squared_error(y, y_pred) == 0.0


# TEST 2: Multiple values with nonzero errors
def test_nonzero_errors():

    y = np.array([10, 20])
    y_pred = np.array([8, 18])

    assert mean_squared_error(y, y_pred) == 4.0


# TEST 3: Different array shapes should raise ValueError
def test_mismatched_shapes():

    y = np.array([[10], [20]])
    y_pred = np.array([10, 20])

    with pytest.raises(ValueError):
        mean_squared_error(y, y_pred)


# Common test data
y = np.array([[10], [20], [30]])
y_pred = np.array([[12], [18], [33]])


# -------------------------
# Mean Squared Error (MSE)
# -------------------------

def test_mse_calculates_correctly():
    result = mean_squared_error(y, y_pred)
    assert result == pytest.approx(17 / 3)


def test_mse_returns_zero_for_perfect_predictions():
    result = mean_squared_error(y, y)
    assert result == 0


def test_mse_rejects_shape_mismatch():
    invalid_prediction = np.array([[12], [18]])

    with pytest.raises(ValueError):
        mean_squared_error(y, invalid_prediction)


# -------------------------
# Mean Absolute Error (MAE)
# -------------------------

def test_mae_calculates_correctly():
    result = mean_absolute_error(y, y_pred)
    assert result == pytest.approx(7 / 3)


def test_mae_returns_zero_for_perfect_predictions():
    result = mean_absolute_error(y, y)
    assert result == 0


def test_mae_rejects_shape_mismatch():
    invalid_prediction = np.array([[12], [18]])

    with pytest.raises(ValueError):
        mean_absolute_error(y, invalid_prediction)


# -------------------------
# Root Mean Squared Error (RMSE)
# -------------------------

def test_rmse_calculates_correctly():
    result = root_mean_squared_error(y, y_pred)
    assert result == pytest.approx(np.sqrt(17 / 3))


def test_rmse_returns_zero_for_perfect_predictions():
    result = root_mean_squared_error(y, y)
    assert result == 0


def test_rmse_rejects_shape_mismatch():
    invalid_prediction = np.array([[12], [18]])

    with pytest.raises(ValueError):
        root_mean_squared_error(y, invalid_prediction)


# -------------------------
# R-squared (R²)
# -------------------------

def test_r2_calculates_correctly():
    result = r2_score(y, y_pred)
    assert result == pytest.approx(0.915)


def test_r2_returns_one_for_perfect_predictions():
    result = r2_score(y, y)
    assert result == 1.0


def test_r2_can_be_negative():
    poor_predictions = np.array([[30], [20], [10]])

    result = r2_score(y, poor_predictions)
    assert result == pytest.approx(-3.0)


def test_r2_returns_zero_for_constant_target_with_imperfect_predictions():
    constant_y = np.array([[10], [10], [10]])
    predictions = np.array([[12], [10], [8]])

    result = r2_score(constant_y, predictions)
    assert result == 0.0


def test_r2_returns_one_for_constant_target_with_perfect_predictions():
    constant_y = np.array([[10], [10], [10]])

    result = r2_score(constant_y, constant_y)
    assert result == 1.0


def test_r2_rejects_shape_mismatch():
    invalid_prediction = np.array([[12], [18]])

    with pytest.raises(ValueError):
        r2_score(y, invalid_prediction)

