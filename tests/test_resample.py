"""
Python-SoXR
https://github.com/dofuuz/python-soxr

SPDX-FileCopyrightText: (c) 2021 Myungchul Keum
SPDX-License-Identifier: LGPL-2.1-or-later

High quality, one-dimensional sample-rate conversion library for Python.
Python-SoXR is a Python wrapper of libsoxr.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest
import soxr


@pytest.mark.parametrize('in_rate, out_rate', [(100, 0), (50, -1), (0, 100.5), (-1.5, 100), (float('nan'), 100), (100, float('inf'))])
def test_bad_sr(in_rate, out_rate):
    # test invalid samplerate
    x = np.zeros(100)
    with pytest.raises(ValueError):
        soxr.resample(x, in_rate, out_rate)
    with pytest.raises(ValueError):
        soxr.ResampleStream(in_rate, out_rate, 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int16, np.int32])
def test_dtype(dtype):
    # test dtype i/o
    x = np.random.randn(100).astype(dtype)

    y = soxr.resample(x, 100, 200)

    assert x.dtype == y.dtype


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int16, np.int32])
def test_equal_rate_copy(dtype):
    # The default processing precision cannot represent all int32 and float64 samples.
    x = np.arange(4096).reshape(-1, 2).astype(dtype)
    if dtype == np.int32:
        x += 2**25
    if dtype == np.float64:
        x += 1e-10

    for samples in (x, x[:, 0], x[::2], np.asfortranarray(x)):
        y = soxr.resample(samples, 16000, 16000)
        assert y.dtype == samples.dtype
        np.testing.assert_array_equal(y, samples)
        assert not np.shares_memory(y, samples)


def test_equal_rate_checks():
    x = np.zeros(16)
    for rate in (0, -1, np.inf):
        with pytest.raises(ValueError):
            soxr.resample(x, rate, rate)
    with pytest.raises(ValueError):
        soxr.resample(x, 16000, 16000, quality='invalid')
    with pytest.raises(ValueError):
        soxr.resample(np.zeros((16, 0)), 16000, 16000)
    with pytest.raises(TypeError):
        soxr.resample(x.astype(np.int8), 16000, 16000)


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128, np.int8, np.int64])
def test_bad_dtype(dtype):
    # test invalid dtype
    x = np.zeros(100, dtype=dtype)
    with pytest.raises((TypeError, ValueError)):
        soxr.resample(x, 100, 200)


@pytest.mark.parametrize('in_rate, out_rate', [(44100, 32000), (32000, 44100)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_divide_match(in_rate, out_rate, dtype):
    # test resample()
    x = np.random.randn(25999,2).astype(dtype)

    y_oneshot = soxr._resample_oneshot(x, in_rate, out_rate)
    y_divide = soxr.resample(x, in_rate, out_rate)
    y_split = soxr.resample(np.asfortranarray(x), in_rate, out_rate)

    assert np.all(y_oneshot == y_divide)
    assert np.all(y_oneshot == y_split)


@pytest.mark.parametrize('in_rate, out_rate', [(44100, 32000), (32000, 44100)])
@pytest.mark.parametrize('length', [0, 1, 2, 99, 100, 101, 31999, 32000, 32001, 34828, 34829, 34830, 44099, 44100, 44101, 47999, 48000, 48001, 66149, 66150, 266151])
def test_length_match(in_rate, out_rate, length):
    # test sliced array with various length
    x = np.random.randn(266151, 2).astype(np.float32)

    y_oneshot = soxr._resample_oneshot(x[:length], in_rate, out_rate)
    y_divide = soxr.resample(x[:length], in_rate, out_rate)
    y_split = soxr.resample(np.asfortranarray(x)[:length], in_rate, out_rate)

    assert np.all(y_oneshot == y_divide)
    assert np.all(y_oneshot == y_split)


@pytest.mark.parametrize('channels', [1, 2, 3, 5, 7, 24, 49])
def test_channel_match(channels):
    # test sliced array with various channel number
    x = np.random.randn(15013, 49).astype(np.float32)

    y_oneshot = soxr._resample_oneshot(x[:, :channels], 44100, 32000)
    y_divide = soxr.resample(x[:, :channels], 44100, 32000)
    y_split = soxr.resample(np.asfortranarray(x)[:, :channels], 44100, 32000)

    assert np.all(y_oneshot == y_divide)
    assert np.all(y_oneshot == y_split)


def stream_resample(x, in_rate, out_rate, chunk_size, dtype):
    channels = x.shape[1]

    rs_stream = soxr.ResampleStream(in_rate, out_rate, channels, dtype=dtype)

    y_list = [np.ndarray([0, channels], dtype=dtype)]
    for idx in range(0, len(x), chunk_size):
        end = idx + chunk_size
        eof = False
        if len(x) <= end:
            eof = True
            end = len(x)
        y_chunk = rs_stream.resample_chunk(x[idx:end], last=eof)
        y_list.append(y_chunk)

    return np.concatenate(y_list)


@pytest.mark.parametrize('in_rate, out_rate', [(44100, 32000), (32000, 44100)])
@pytest.mark.parametrize('chunk_size', [17, 509, 44100])
@pytest.mark.parametrize('length', [0, 100, 31999, 44100, 166151])
@pytest.mark.parametrize('dtype', ['float32', np.float64])
def test_stream_length(in_rate, out_rate, chunk_size, length, dtype):
    # test resample_chunk() with various length and chunk size
    x = np.random.randn(length, 1).astype(dtype)  # 1ch

    y_oneshot = soxr._resample_oneshot(x, in_rate, out_rate)
    y_stream = stream_resample(x, in_rate, out_rate, chunk_size, dtype)

    assert np.all(y_oneshot == y_stream)


@pytest.mark.parametrize('in_rate, out_rate', [(48000, 22050), (8000, 48000)])
@pytest.mark.parametrize('chunk_size', [50, 101])
@pytest.mark.parametrize('length', [1, 101, 32000, 44101, 49999])
@pytest.mark.parametrize('dtype', ['int32', np.int16])
def test_stream_int(in_rate, out_rate, chunk_size, length, dtype):
    # test int resample_chunk() with various length and chunk size
    x = (np.random.randn(length, 2) * 5000).astype(dtype)   # 2ch

    y_oneshot = soxr._resample_oneshot(x, in_rate, out_rate)
    y_stream = stream_resample(x, in_rate, out_rate, chunk_size, dtype)

    assert np.allclose(y_oneshot, y_stream, atol=2)


def make_tone(freq, sr, duration):
    # make reference tone
    length = int(sr * duration)
    sig = np.sin(2 * np.pi * freq / sr * np.arange(length))
    sig = sig * np.hanning(length)
    
    return np.stack([sig, np.zeros_like(sig)], axis=-1)


@pytest.mark.parametrize('in_rate,out_rate', [(44100, 22050), (22050, 32000)])
@pytest.mark.parametrize('quality', [soxr.VHQ, 'HQ', 'SOXR_MQ', 'lq', 'soxr_qq'])
def test_quality_sine(in_rate, out_rate, quality):
    # compare result with reference
    FREQ = 32.0
    DURATION = 2.0

    x = make_tone(FREQ, in_rate, DURATION)
    y = make_tone(FREQ, out_rate, DURATION)

    y_pred = soxr.resample(x, in_rate, out_rate, quality=quality)
    y_split = soxr.resample(np.asfortranarray(x), in_rate, out_rate, quality=quality)

    assert np.allclose(y, y_pred, atol=1e-4)
    assert np.allclose(y, y_split, atol=1e-4)


@pytest.mark.parametrize('in_rate,out_rate', [(48000, 24000), (32000, 44100)])
@pytest.mark.parametrize('dtype', [np.int32, np.int16])
def test_int_sine(in_rate, out_rate, dtype):
    # compare result with reference (int I/O)
    FREQ = 32.0
    DURATION = 2.0

    x = (make_tone(FREQ, in_rate, DURATION) * 16384).astype(dtype)
    y = (make_tone(FREQ, out_rate, DURATION) * 16384).astype(dtype)

    y_pred = soxr.resample(x, in_rate, out_rate)
    y_split = soxr.resample(np.asfortranarray(x), in_rate, out_rate)
    y_oneshot = soxr._resample_oneshot(x, in_rate, out_rate)

    assert np.allclose(y, y_pred, atol=2)
    assert np.allclose(y, y_split, atol=2)
    assert np.allclose(y_oneshot, y_pred, atol=2)
    assert np.allclose(y_oneshot, y_split, atol=2)


@pytest.mark.parametrize('num_task', [2, 3, 5, 7, 9, 12, 17, 32])
def test_multithread(num_task):
    # test multi-thread operation
    x = np.random.randn(75999, 2).astype(np.float32)

    with ThreadPoolExecutor() as p:
        results = p.map(
            partial(soxr.resample, in_rate=44100, out_rate=32000),
            [x] * num_task
        )
    results = list(results)

    assert np.all(results[-2] == results[-1])


@pytest.mark.parametrize('num_task', [2, 3, 4, 6, 8, 15, 18, 24])
def test_mt_dither(num_task):
    # test dithering randomness and multi-thread operation
    x = (np.random.randn(70001, 2) * 5000).astype(np.int16)

    with ThreadPoolExecutor() as p:
        results = p.map(
            partial(soxr.resample, in_rate=32000, out_rate=48000),
            [x] * num_task
        )
    results = list(results)

    assert np.allclose(results[0], results[1], atol=2)

    try:
        assert np.all(results[-2] == results[-1])
    except AssertionError:
        pytest.xfail("Random dithering seed used. May produce slightly different result when using int I/O.")


@pytest.mark.parametrize('in_rate,out_rate', [(48000, 12000), (44100, 22050), (22050, 32000)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32, np.int16])
def test_vr_sine(in_rate, out_rate, dtype):
    # VR mode: change I/O ratio on the way and compare result with reference
    FREQ = 32.0
    DURATION = 2.0
    scale = 16384 if np.issubdtype(dtype, np.integer) else 1

    x1 = (make_tone(FREQ, in_rate, DURATION) * scale).astype(dtype)
    x2 = (make_tone(FREQ, out_rate, DURATION) * scale).astype(dtype)
    y1 = (make_tone(FREQ, out_rate, DURATION) * scale).astype(dtype)
    y2 = (make_tone(FREQ, in_rate, DURATION) * scale).astype(dtype)

    rs = soxr.ResampleStream(4, 1, 2, dtype=dtype, vr=True)     # max I/O ratio: 4
    rs.set_io_ratio(in_rate, out_rate)
    y1_pred = rs.resample_chunk(x1)
    rs.set_io_ratio(out_rate, in_rate)
    y2_pred = rs.resample_chunk(x2, last=True)

    y = np.concatenate([y1, y2])
    y_pred = np.concatenate([y1_pred, y2_pred])

    # Input pending at set_io_ratio() is resampled with new ratio. So length differs slightly.
    # Compare y1 from the start and y2 from the end. (VR engine has ~2 samples of delay)
    assert y_pred.dtype == y.dtype
    assert abs(len(y_pred) - len(y)) < 0.03 * len(y)
    assert np.allclose(y1, y_pred[:len(y1)], atol=0.05 * scale)
    assert np.allclose(y2, y_pred[-len(y2):], atol=0.05 * scale)


@pytest.mark.parametrize('old_ratio,new_ratio', [(1.25, 1.75), (1.75, 1.25)])
def test_vr_slew(old_ratio, new_ratio):
    # Quadrature channels let us measure local frequency without FFT binning.
    frequency = 1 / 64  # Cycles per input sample
    phase = 2 * np.pi * frequency * np.arange(32768)
    tone = np.column_stack((np.cos(phase), np.sin(phase)))
    slew_len = 4096  # Output samples

    def transition(length):
        rs = soxr.ResampleStream(2, 1, 2, dtype=np.float64, vr=True)
        rs.set_io_ratio(old_ratio, 1)
        rs.resample_chunk(tone[:8192])
        rs.set_io_ratio(new_ratio, 1, slew_len=length)
        body = rs.resample_chunk(tone[8192:])
        tail = rs.resample_chunk(tone[:0], last=True)
        return np.concatenate((body, tail))

    def measured_ratio(output, start, stop):
        segment = output[start:stop]
        assert len(segment) == stop - start
        z = segment[:, 0] + 1j * segment[:, 1]
        return np.mean(np.angle(z[1:] * z[:-1].conj())) / (2 * np.pi * frequency)

    ramp = transition(slew_len)
    step = transition(0)
    # Index from the first output after the change. Use broad interior
    # windows away from the boundary to allow for filter buffering.
    first = measured_ratio(ramp, slew_len // 8, slew_len // 4)
    last = measured_ratio(ramp, 3 * slew_len // 4, 7 * slew_len // 8)
    lo, hi = sorted((old_ratio, new_ratio))
    assert lo < first < hi
    assert lo < last < hi
    assert (last - first) / (new_ratio - old_ratio) > 0.25

    assert measured_ratio(step, slew_len // 8, slew_len // 4) == pytest.approx(
        new_ratio, abs=0.01
    )
    assert measured_ratio(ramp, 5 * slew_len // 4, 3 * slew_len // 2) == pytest.approx(
        new_ratio, abs=0.01
    )


@pytest.mark.parametrize('chunk_size', [1, 17, 509])
def test_vr_chunk_match(chunk_size):
    # VR output should not depend on chunk size (incl. ratio change on the way)
    x = np.random.randn(20011, 2).astype(np.float32)

    def run(chunk):
        rs = soxr.ResampleStream(3, 1, 2, vr=True)
        y_list = []
        for part, io_ratio in [(x[:10000], 1.7), (x[10000:], 0.6)]:
            rs.set_io_ratio(io_ratio, 1)
            y_list += [rs.resample_chunk(part[i:i + chunk]) for i in range(0, len(part), chunk)]
        y_list.append(rs.resample_chunk(x[:0], last=True))
        return np.concatenate(y_list)

    y_whole = run(len(x))
    y_chunk = run(chunk_size)

    assert y_whole.shape == y_chunk.shape
    assert np.all(y_whole == y_chunk)


@pytest.mark.parametrize('in_rate, out_rate, slew_len', [
    (float('nan'), 1, 0), (float('inf'), 1, 0), (1, float('inf'), 0), (-1, 1, 0), (1, 0, 0),
    (1e30, 1, 0), (1, 1e30, 0), (1, 1, -1), (1, 1, 2**32)])
def test_vr_bad_ratio(in_rate, out_rate, slew_len):
    # these values crash or hang libsoxr. Should be rejected
    rs = soxr.ResampleStream(4, 1, 1, vr=True)
    with pytest.raises(ValueError):
        rs.set_io_ratio(in_rate, out_rate, slew_len)
