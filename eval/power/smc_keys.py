"""Enumerate AppleSMC keys (no root) and print power-like float keys ('P***' of type flt).
    python smc_keys.py [prefix=P] [watch_s]"""
import ctypes as C, ctypes.util, struct, sys, time

IOK = C.CDLL(ctypes.util.find_library("IOKit"))
IOK.IOServiceMatching.restype = C.c_void_p; IOK.IOServiceMatching.argtypes = [C.c_char_p]
IOK.IOServiceGetMatchingService.restype = C.c_uint32; IOK.IOServiceGetMatchingService.argtypes = [C.c_uint32, C.c_void_p]
IOK.IOServiceOpen.argtypes = [C.c_uint32, C.c_uint32, C.c_uint32, C.POINTER(C.c_uint32)]
IOK.IOConnectCallStructMethod.argtypes = [C.c_uint32, C.c_uint32, C.c_void_p, C.c_size_t, C.c_void_p, C.POINTER(C.c_size_t)]
mach = C.CDLL(None); task_self = C.c_uint32.in_dll(mach, "mach_task_self_")


class Vers(C.Structure):
    _fields_ = [("major", C.c_uint8), ("minor", C.c_uint8), ("build", C.c_uint8), ("reserved", C.c_uint8), ("release", C.c_uint16)]


class PLimit(C.Structure):
    _fields_ = [("version", C.c_uint16), ("length", C.c_uint16), ("cpu", C.c_uint32), ("gpu", C.c_uint32), ("mem", C.c_uint32)]


class KeyInfo(C.Structure):
    _fields_ = [("dataSize", C.c_uint32), ("dataType", C.c_uint32), ("dataAttributes", C.c_uint8)]


class KeyData(C.Structure):
    _fields_ = [("key", C.c_uint32), ("vers", Vers), ("pLimitData", PLimit), ("keyInfo", KeyInfo), ("result", C.c_uint8),
                ("status", C.c_uint8), ("data8", C.c_uint8), ("data32", C.c_uint32), ("bytes", C.c_uint8 * 32)]


svc = IOK.IOServiceGetMatchingService(0, IOK.IOServiceMatching(b"AppleSMC"))
conn = C.c_uint32()
assert IOK.IOServiceOpen(svc, task_self, 0, C.byref(conn)) == 0, "IOServiceOpen failed"


def call(inp):
    out = KeyData(); n = C.c_size_t(C.sizeof(KeyData))
    r = IOK.IOConnectCallStructMethod(conn.value, 2, C.byref(inp), C.sizeof(KeyData), C.byref(out), C.byref(n))
    return out if r == 0 else None


def k2i(k):
    return struct.unpack(">I", k.encode())[0]


def i2k(i):
    return struct.pack(">I", i).decode("latin1")


def info(key):
    d = KeyData(); d.key = k2i(key); d.data8 = 9
    o = call(d)
    return (o.keyInfo.dataSize, i2k(o.keyInfo.dataType)) if o and o.result == 0 else None


def read(key):
    inf = info(key)
    if not inf:
        return None
    d = KeyData(); d.key = k2i(key); d.keyInfo.dataSize = inf[0]; d.data8 = 5
    o = call(d)
    if not o or o.result:
        return None
    b = bytes(o.bytes[:inf[0]])
    if inf[1] == "flt " and inf[0] == 4:
        return struct.unpack("<f", b)[0]
    return b


def keys():
    n = struct.unpack(">I", read("#KEY"))[0]
    for i in range(n):
        d = KeyData(); d.data8 = 8; d.data32 = i
        o = call(d)
        if o and o.result == 0:
            yield i2k(o.key)


if __name__ == "__main__":
    pre = sys.argv[1] if len(sys.argv) > 1 else "P"
    ks = [k for k in keys() if k.startswith(pre) and (info(k) or (0, ""))[1] == "flt "]
    if len(sys.argv) > 2:
        print(" ".join(ks))
        for _ in range(int(sys.argv[2])):
            print(" ".join(f"{k}={read(k):.2f}" for k in ks if isinstance(read(k), float))); time.sleep(1)
    else:
        for k in ks:
            print(k, read(k))
