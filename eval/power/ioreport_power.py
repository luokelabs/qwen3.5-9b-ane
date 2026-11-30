"""Per-block SoC power from IOReport "Energy Model" channels, no sudo (ctypes, same source as mactop/powermetrics).
    python ioreport_power.py list [ms]          # every channel's mean W over one window
    python ioreport_power.py log <out.jsonl> [ms]  # one line per window: {"t": end time, "ch": {name: W}}
Library use: P = IOPower(); P.sample() -> {name: W since last sample}."""
import ctypes as C, ctypes.util, json, sys, time

CF = C.CDLL(ctypes.util.find_library("CoreFoundation"))
IOR = C.CDLL("/usr/lib/libIOReport.dylib")
vp, u64, i64 = C.c_void_p, C.c_uint64, C.c_int64
CF.CFStringCreateWithCString.restype = vp; CF.CFStringCreateWithCString.argtypes = [vp, C.c_char_p, C.c_uint32]
CF.CFStringGetCString.restype = C.c_bool; CF.CFStringGetCString.argtypes = [vp, C.c_char_p, i64, C.c_uint32]
CF.CFDictionaryGetValue.restype = vp; CF.CFDictionaryGetValue.argtypes = [vp, vp]
CF.CFArrayGetCount.restype = i64; CF.CFArrayGetCount.argtypes = [vp]
CF.CFArrayGetValueAtIndex.restype = vp; CF.CFArrayGetValueAtIndex.argtypes = [vp, i64]
CF.CFRelease.argtypes = [vp]
IOR.IOReportCopyChannelsInGroup.restype = vp; IOR.IOReportCopyChannelsInGroup.argtypes = [vp, vp, u64, u64, u64]
IOR.IOReportCreateSubscription.restype = vp; IOR.IOReportCreateSubscription.argtypes = [vp, vp, C.POINTER(vp), u64, vp]
IOR.IOReportCreateSamples.restype = vp; IOR.IOReportCreateSamples.argtypes = [vp, vp, vp]
IOR.IOReportCreateSamplesDelta.restype = vp; IOR.IOReportCreateSamplesDelta.argtypes = [vp, vp, vp]
for f in ("IOReportChannelGetChannelName", "IOReportChannelGetUnitLabel", "IOReportChannelGetGroup",
          "IOReportChannelGetSubGroup"):
    getattr(IOR, f).restype = vp; getattr(IOR, f).argtypes = [vp]
IOR.IOReportSimpleGetIntegerValue.restype = i64; IOR.IOReportSimpleGetIntegerValue.argtypes = [vp, C.c_int32]
UTF8 = 0x08000100


def cfs(s):
    return CF.CFStringCreateWithCString(None, s.encode(), UTF8)


def pys(r):
    if not r:
        return ""
    b = C.create_string_buffer(256)
    return b.value.decode() if CF.CFStringGetCString(r, b, 256, UTF8) else ""


SCALE = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}


class IOPower:
    def __init__(self, group="Energy Model"):
        ch = IOR.IOReportCopyChannelsInGroup(cfs(group), None, 0, 0, 0)
        self.subbed = vp()
        self.sub = IOR.IOReportCreateSubscription(None, ch, C.byref(self.subbed), 0, None)
        self.prev, self.t = IOR.IOReportCreateSamples(self.sub, self.subbed, None), time.time()

    def sample(self):
        cur, t = IOR.IOReportCreateSamples(self.sub, self.subbed, None), time.time()
        d = IOR.IOReportCreateSamplesDelta(self.prev, cur, None)
        CF.CFRelease(self.prev); self.prev, dt, self.t = cur, t - self.t, t
        arr = CF.CFDictionaryGetValue(d, cfs("IOReportChannels"))
        out = {}
        for i in range(CF.CFArrayGetCount(arr)):
            c = CF.CFArrayGetValueAtIndex(arr, i)
            unit = pys(IOR.IOReportChannelGetUnitLabel(c)).strip()
            if unit not in SCALE:
                continue
            name = pys(IOR.IOReportChannelGetChannelName(c))
            out[name] = out.get(name, 0.0) + IOR.IOReportSimpleGetIntegerValue(c, 0) * SCALE[unit] / dt
        CF.CFRelease(d)
        return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "list":
        P = IOPower(); time.sleep(int(sys.argv[2] if len(sys.argv) > 2 else 1000) / 1000)
        for k, v in sorted(P.sample().items(), key=lambda x: -x[1]):
            print(f"{v:9.4f} W  {k}")
    else:
        out, ms = open(sys.argv[2], "a"), int(sys.argv[3] if len(sys.argv) > 3 else 1000)
        P = IOPower()
        while True:
            time.sleep(ms / 1000)
            out.write(json.dumps({"t": time.time(), "ch": {k: round(v, 5) for k, v in P.sample().items()}}) + "\n")
            out.flush()
