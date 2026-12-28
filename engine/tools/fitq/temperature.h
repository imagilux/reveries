#pragma once

// A search keeps all of a chip busy from its first moment, some
// cards get too hot before their fans are up. The driver then
// switches the PC off. So: pauses while it is hot

#include "ggml-backend.h"

#include <chrono>
#include <string>

class fitq_temperature {
public:
    // folder: where the driver has the sensors of a device.
    // limit: degrees C, 0: none, -1: 20 below that of the card
    explicit fitq_temperature(const std::string & folder, int limit = -1);
    static std::string folder_of(ggml_backend_dev_t dev); // "" if there is none

    bool   known()  const { return !path.empty(); }
    int    limit()  const { return hot; }
    double paused() const { return seconds; }
    int    read()   const; // the hottest spot, -1 if that fails
    void   wait();         // until it is cool enough

private:
    std::string path;
    int         hot     = 0;
    double      seconds = 0.0;
    std::chrono::steady_clock::time_point last;
};
