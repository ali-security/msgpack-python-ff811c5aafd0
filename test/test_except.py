#!/usr/bin/env python

from pytest import raises
from msgpack import packb, unpackb, Unpacker, FormatError, StackError, OutOfData

import datetime


class DummyException(Exception):
    pass


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


def test_unpacker_should_not_crash_after_list_hook_exception():
    def hook(lst):
        raise DummyException

    up = Unpacker(list_hook=hook)
    up.feed(b"\x91\xc4\x00")  # fixarray(1) [empty bin8]: list_hook raises
    with raises(DummyException):
        up.unpack()
    up.feed(packb(None))
    # resuming from a corrupt parser context reads far past the buffer
    assert list(up)[-1] is None


def test_unpacker_should_not_crash_after_nested_hook_exception():
    def object_hook(obj):
        if "buzz" in obj:
            raise DummyException
        return obj

    def object_pairs_hook(pairs):
        pairs = list(pairs)
        if ("buzz", 1) in pairs:
            raise DummyException
        return pairs

    for kwargs, expected in (
        ({"object_hook": object_hook}, {"spam": "eggs"}),
        ({"object_pairs_hook": object_pairs_hook}, [("spam", "eggs")]),
    ):
        up = Unpacker(**kwargs)
        # the hook raises on the inner map, after its key was consumed
        up.feed(packb({"fizz": {"buzz": 1}}))
        with raises(DummyException):
            up.unpack()
        up.feed(packb({"spam": "eggs"}))
        # resuming the inner map reuses its released key and overflows it
        assert list(up)[-1] == expected


def test_unpacker_should_not_crash_after_format_or_stack_error():
    up = Unpacker()
    # leaves nested containers behind in the parser stack
    up.feed(packb([[[1]], {"a": {"b": [2]}}]))
    assert up.unpack() == [[[1]], {"a": {"b": [2]}}]
    up.feed(b"\x91\x91\x81\xa1a\x91\xc1")  # [[{"a": [(undefined tag)]}]]
    with raises(FormatError):
        up.skip()

    up = Unpacker()
    up.feed(b"\x91\x91\x81\xa1a\x91\xc1")
    with raises(FormatError):
        up.unpack()

    up = Unpacker()
    up.feed(b"\x81\xa1a" + b"\x91" * 3000)  # {"a": nested fixarray(len=1)}
    with raises(StackError):
        up.unpack()
