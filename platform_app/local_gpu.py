"""Coordinate GPU ownership among local workers in the platform server."""

import threading


_GPU = threading.Lock()


def reserve():
    if not _GPU.acquire(blocking=False):
        raise ValueError('本机 GPU 已被其他平台任务占用，请等待完成后再试。')


def release():
    _GPU.release()


def is_busy():
    return _GPU.locked()


def run_reserved(target, *args):
    """Release the reservation transferred by the worker's caller."""
    try:
        target(*args)
    finally:
        release()
