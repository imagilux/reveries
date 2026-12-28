#include "temperature.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <thread>

static constexpr int    MARGIN  = 20;   // degrees below the limit of a card
static constexpr int    USUAL   = 90;   // if it does not tell its limit
static constexpr int    COOLER  = 8;    // goes on so far below
static constexpr double LONGEST = 60.0; // seconds, a sensor can be stuck

static std::string first_line(const std::string & path) {
    std::ifstream f(path);
    std::string res;
    std::getline(f, res);
    return res;
}

static int degrees(const std::string & path) {
    std::ifstream f(path);
    int res = -1000;
    return f >> res ? res/1000 : -1;
}

std::string fitq_temperature::folder_of(ggml_backend_dev_t dev) {
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.device_id ? "/sys/bus/pci/devices/" + std::string(props.device_id) + "/hwmon" : "";
}

fitq_temperature::fitq_temperature(const std::string & folder, int limit) {
    std::error_code ec;
    std::string sensor;
    for (const auto & entry : std::filesystem::directory_iterator(folder, ec)) {
        // the hottest spot is called junction. Older cards have one
        // sensor, at the edge
        for (int i = 1; i < 10; i++) {
            const std::string s     = entry.path().string() + "/temp" + std::to_string(i);
            const bool        first = first_line(s + "_label") == "junction";
            if (degrees(s + "_input") >= 0 && (sensor.empty() || first)) {
                sensor = s;
            }
            if (first) {
                break;
            }
        }
    }
    if (sensor.empty()) {
        return;
    }
    path = sensor + "_input";
    const int most = degrees(sensor + "_crit");
    hot = limit >= 0 ? limit : most > 60 ? most - MARGIN : USUAL;
}

int fitq_temperature::read() const {
    return degrees(path);
}

void fitq_temperature::wait() {
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
    if (!known() || hot == 0 || since(last) < 0.005) {
        return;
    }
    if (read() >= hot) {
        const auto t0 = clock::now();
        // a reading that fails does not mean cool
        for (int now = hot; (now < 0 || now > hot - COOLER) && since(t0) < LONGEST; now = read()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        seconds += since(t0);
    }
    last = clock::now();
}
