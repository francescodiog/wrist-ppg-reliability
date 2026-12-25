import numpy as np

from src import config
from src.windows import cut_windows, label_windows, move_earlier


def test_number_of_windows():
    signal = np.zeros(20 * config.PPG_HZ)
    assert cut_windows(signal, config.PPG_HZ).shape == (7, 8 * config.PPG_HZ)


def test_windows_start_every_two_seconds():
    time = np.arange(20 * config.PPG_HZ) / config.PPG_HZ
    windows = cut_windows(time, config.PPG_HZ)
    np.testing.assert_allclose(windows[:, 0], [0, 2, 4, 6, 8, 10, 12])


def test_ppg_and_accelerometer_cover_the_same_time():
    ppg_time = np.arange(20 * config.PPG_HZ) / config.PPG_HZ
    acc_time = np.arange(20 * config.ACC_HZ) / config.ACC_HZ
    acc = np.column_stack([acc_time, acc_time, acc_time])
    ppg_windows = cut_windows(ppg_time, config.PPG_HZ)
    acc_windows = cut_windows(acc, config.ACC_HZ)
    assert acc_windows.shape == (7, 8 * config.ACC_HZ, 3)
    np.testing.assert_allclose(ppg_windows[:, 0], acc_windows[:, 0, 0])


def test_activity_is_the_most_common_one():
    activity = np.repeat([1, 2], [11 * config.ACTIVITY_HZ, 9 * config.ACTIVITY_HZ])
    main, mixed = label_windows(activity)
    assert main.tolist() == [1, 1, 1, 1, 2, 2, 2]
    assert mixed.tolist() == [False, False, True, True, True, True, False]


def test_tie_with_a_transition_is_a_transition():
    activity = np.repeat([3, 0], [4 * config.ACTIVITY_HZ, 4 * config.ACTIVITY_HZ])
    main, mixed = label_windows(activity)
    assert main.tolist() == [0]
    assert mixed.tolist() == [True]


def test_move_earlier():
    signal = np.array([1.0, 2, 3, 4, 5])
    np.testing.assert_array_equal(move_earlier(signal, 2), [3, 4, 5, 5, 5])
    np.testing.assert_array_equal(move_earlier(signal, 0), signal)