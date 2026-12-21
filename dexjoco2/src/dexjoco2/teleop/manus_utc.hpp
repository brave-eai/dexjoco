#pragma once

#include <cstdint>
#include <ctime>
#include <limits>
#include "ManusSDK.h"
#include "sharpa_hand.pb.h"

namespace dexjoco2 {

// ManusTimestamp.time is a packed calendar, NOT nanoseconds since an epoch.
// The SDK documents non-timecode fraction as milliseconds and publishTime as UTC.
inline bool utc_stamp(const ManusTimestampInfo& info, int32_t& sec, int32_t& nanosec) {
    if (info.timecode || info.year < 1970 || info.year > 2038 || info.month < 1 || info.month > 12
        || info.day < 1 || info.day > 31 || info.hour > 23 || info.minute > 59
        || info.second > 59 || info.fraction > 999) return false;
    std::tm calendar{};
    calendar.tm_year = static_cast<int>(info.year) - 1900;
    calendar.tm_mon = info.month - 1;
    calendar.tm_mday = info.day;
    calendar.tm_hour = info.hour;
    calendar.tm_min = info.minute;
    calendar.tm_sec = info.second;
    // timegm interprets UTC regardless of the client's local timezone/DST.
    const std::time_t epoch = timegm(&calendar);
    if (epoch < 0 || epoch > std::numeric_limits<int32_t>::max()) return false;
    // timegm normalizes invalid dates (e.g. February 30); reject those too.
    if (calendar.tm_year != static_cast<int>(info.year) - 1900 || calendar.tm_mon != info.month - 1
        || calendar.tm_mday != info.day || calendar.tm_hour != info.hour
        || calendar.tm_min != info.minute || calendar.tm_sec != info.second) return false;
    sec = static_cast<int32_t>(epoch);
    nanosec = static_cast<int32_t>(info.fraction) * 1000000;
    return true;
}

inline bool set_mocap_timestamp(proto::MocapKeypoints& message, ManusTimestamp original) {
    ManusTimestampInfo info{};
    int32_t sec = 0, nanosec = 0;
    if (CoreSdk_GetTimestampInfo(original, &info) != SDKReturnCode::SDKReturnCode_Success
        || !utc_stamp(info, sec, nanosec)) return false;
    auto* stamp = message.mutable_header()->mutable_stamp();
    stamp->set_sec(sec);
    stamp->set_nanosec(nanosec);
    // Wire-compatible RawClockFields (dexjoco2/teleop/proto/raw_clock.proto).
    // Old SDK bindings retain these unknown fields without regeneration.
    auto* extra = message.GetReflection()->MutableUnknownFields(&message);
    extra->AddVarint(100, original.time);
    extra->AddVarint(101, 1);  // unix_utc_ms_v1
    return true;
}

}  // namespace dexjoco2
