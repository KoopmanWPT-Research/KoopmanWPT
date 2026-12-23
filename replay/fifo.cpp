// One-second FIFO model for a sequence of ten-minute rate forecasts.
// Compile with a C++17 compiler. Input is supplied on stdin by replay.py.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <vector>

using Count = std::int64_t;
constexpr int day = 144, deadline = 10;

struct Stats {
    Count total = 0, pod_seconds = 0, wait = 0, timeouts = 0;
    std::array<Count, deadline> hist{};  // served requests by wait in seconds
};

struct Queue {
    std::array<int, deadline> age{};
    void run(Stats &s, int incoming, int pods, int seconds, bool drain = false) {
        // Each pod serves five requests a second. The last nine seconds clear
        // existing work after the day and do not add to the provisioning budget.
        if (!drain) s.pod_seconds += Count(pods) * seconds;
        s.total += Count(incoming) * seconds;
        while (seconds > 0) {
            auto previous = age;
            age[0] = incoming;
            int free = 5 * pods;
            std::array<int, deadline> served{};
            for (int i = deadline - 1; i >= 0; --i) {
                served[i] = std::min(age[i], free);
                free -= served[i];
                age[i] -= served[i];
            }
            const int expired = age.back();
            for (int i = deadline - 1; i > 0; --i) age[i] = age[i-1];
            age[0] = 0;
            // At a fixed point all remaining seconds in the interval coincide.
            const int k = (previous == age) ? seconds : 1;
            for (int i = 0; i < deadline; ++i) {
                s.hist[i] += Count(k) * served[i];
                s.wait += Count(k) * i * served[i];
            }
            s.timeouts += Count(k) * expired;
            seconds -= k;
        }
    }
};

int pods(int rate) {
    return std::clamp((2 * rate + 6) / 7, 1, 64);
}

struct Lane {
    int forecast, allocated, id;
    bool operator<(const Lane &other) const {
        // Highest forecast per allocated pod first. Lower index breaks ties.
        int delta = forecast * other.allocated - other.forecast * allocated;
        return delta == 0 ? id > other.id : delta < 0;
    }
};

std::vector<int> read_rates(int count) {
    std::vector<int> x(count);
    for (int &v : x)
        if (!(std::cin >> v) || v < 0 || v >= 100000)
            throw std::runtime_error("missing or invalid rate");
    return x;
}

int main() try {
    int slots, channels, first;
    if (!(std::cin >> slots >> channels >> first) || slots < day ||
        slots > 10000 || channels != 226 || first < 1 || first > 10000000)
        throw std::runtime_error("unexpected replay dimensions");
    auto demand = read_rates((slots + 1) * channels);
    auto forecast = read_rates(slots * channels);
    std::cin >> std::ws;
    if (!std::cin.eof()) throw std::runtime_error("extra rate data");
    std::vector<int> native(forecast.size()), equal(forecast.size(), 1);
    for (int t = 0; t < slots; ++t) {
        int base = t * channels, budget = 0;
        std::priority_queue<Lane> choices;
        for (int c = 0; c < channels; ++c) {
            native[base+c] = pods(forecast[base+c]);
            budget += pods(demand[base+c]);  // last observation only
            choices.push({forecast[base+c], 1, c});
        }
        for (int used = channels; used < budget; ++used) {
            Lane choice = choices.top();
            choices.pop();
            ++equal[base + choice.id];
            if (++choice.allocated < 64) choices.push(choice);
        }
    }
    std::cout << "origin,policy,requests,wait_seconds,timeouts,pod_seconds";
    for (int i=0; i<deadline; ++i) std::cout << ",wait" << i;
    std::cout << '\n';
    for (int o = 0; o+day <= slots; ++o) {
        for (int policy = 0; policy < 3; ++policy) {
            Stats stats;
            for (int c = 0; c < channels; ++c) {
                Queue queue;
                int previous = pods(demand[o*channels+c]);
                for (int j = 0; j < day; ++j) {
                    int k = (o+j)*channels+c;
                    int next = (policy == 0 ? native : equal)[k];
                    int delay = policy == 0 ? (next >= previous ? 60 : 300)
                                            : (policy == 1 ? 60 : 300);
                    int actual = demand[k+channels];
                    queue.run(stats, actual, previous, delay);
                    queue.run(stats, actual, next, 600-delay);
                    previous = next;
                }
                queue.run(stats, 0, previous, 9, true);
            }
            Count count = std::accumulate(stats.hist.begin(), stats.hist.end(), stats.timeouts);
            if (count != stats.total || count == 0) throw std::runtime_error("invalid request count");
            const char *names[] = {"native", "equal60", "equal300"};
            std::cout << o+first << ',' << names[policy] << ',' << count << ','
                      << stats.wait << ',' << stats.timeouts << ',' << stats.pod_seconds;
            for (Count n : stats.hist) std::cout << ',' << n;
            std::cout << '\n';
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
