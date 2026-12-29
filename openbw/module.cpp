// In-process OpenBW BWAPI::AIModule for Pluto 2.0, backed by openbw/serve.py.
#include "bwapi_adapter.h"
#include "decision_cadence.h"

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace vector_bot;

void transfer(int sock, void* data, size_t size, bool reading) {
  auto* bytes = static_cast<unsigned char*>(data);
  while (size) {
    const auto done = reading ? recv(sock, bytes, size, 0) : send(sock, bytes, size, 0);
    if (done < 0 && errno == EINTR) continue;
    if (done <= 0) throw std::runtime_error("Pluto server connection interrupted");
    bytes += done;
    size -= done;
  }
}

class PlutoOpenBWModule : public BWAPI::AIModule {
 public:
  ~PlutoOpenBWModule() override {
    if (socket_ >= 0) close(socket_);
  }

  void onStart() override {
    auto* game = BWAPI::BroodwarPtr;
    if (!game || !game->self())
      throw std::runtime_error("expected an active BWAPI player");
    const auto race = game->self()->getRace();
    if (race != BWAPI::Races::Terran && race != BWAPI::Races::Zerg &&
        race != BWAPI::Races::Protoss)
      throw std::runtime_error("expected Terran, Zerg, or Protoss");

    const char* token = std::getenv("PLUTO_TORCH_TOKEN");
    const char* port = std::getenv("PLUTO_TORCH_PORT");
    const char* host = std::getenv("PLUTO_TORCH_HOST");
    if (!token || std::strlen(token) != 64 || !port)
      throw std::runtime_error("PLUTO_TORCH_PORT and 64-hex PLUTO_TORCH_TOKEN are required");
    const int number = std::stoi(port);
    if (number < 1 || number > 65535)
      throw std::runtime_error("invalid PLUTO_TORCH_PORT");

    socket_ = socket(AF_INET, SOCK_STREAM, 0);
    if (socket_ < 0) throw std::runtime_error("failed to create socket");
    const int yes = 1;
    setsockopt(socket_, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    timeval timeout{30, 0};
    setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(socket_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(number));
    if (host && host[0] != '\0') {
      if (inet_pton(AF_INET, host, &address.sin_addr) != 1)
        throw std::runtime_error("invalid PLUTO_TORCH_HOST IPv4 address");
    } else {
      address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (connect(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0)
      throw std::runtime_error("failed to connect to Pluto inference server");

    const std::string auth = std::string("PTB1") + token;
    transfer(socket_, const_cast<char*>(auth.data()), auth.size(), false);

    std::array<unsigned char, kHelloFixedBytes> hello{};
    transfer(socket_, hello.data(), hello.size(), true);
    if (std::memcmp(hello.data(), "PLO1", 4) != 0)
      throw std::runtime_error("invalid Pluto server handshake");
    std::memcpy(hello.data(), "TPM1", 4);
    uint32_t arms = 0;
    if (!parse_hello(hello.data(), hello.size(), &arms))
      throw std::runtime_error("incompatible Pluto server protocol");
    std::vector<unsigned char> metadata(arms);
    if (arms > 0) transfer(socket_, metadata.data(), metadata.size(), true);

    controller_ = std::make_unique<VirtualController>(game->self()->getID());
    const char* path = std::getenv("PLUTO_TRACE_PATH");
    trace_.open(path ? path : "pluto_openbw_trace.log");
    if (!trace_) throw std::runtime_error("cannot open PLUTO_TRACE_PATH");

    const char* rule = std::getenv("PLUTO_RELEASE_RESIGN");
    if (!rule) rule = std::getenv("PLUTO_NATIVE_RELEASE_RESIGN");
    if (rule && std::strcmp(rule, "0") && std::strcmp(rule, "1"))
      throw std::runtime_error("invalid PLUTO_RELEASE_RESIGN value (expected 0 or 1)");
    release_resign_ = rule && !std::strcmp(rule, "1");
    low_since_ = leave_frame_ = -1;
    left_ = false;
    if (release_resign_) {
      trace_ << "release_resign_v2 enabled=1 threshold_bits=bf666666 min_frame=5760 hold=240 delay=96"
             << std::endl;
    }
  }

  void onFrame() override {
    auto* game = BWAPI::BroodwarPtr;
    const int frame = game->getFrameCount();
    if (game->isReplay() || game->isPaused()) return;
    if (leave_frame_ >= 0) {
      if (!left_ && frame >= leave_frame_) {
        left_ = true;
        trace_ << "release_resign_leave frame=" << frame << std::endl;
        game->leaveGame();
      }
      return;
    }
    if (!cadence_.can_submit(frame, true)) return;

    const auto begin = Clock::now();
    EncodedFrame snapshot;
    std::string error;
    if (!encode_frame(game, controller_.get(), &snapshot, &error))
      throw std::runtime_error("observation encoding failed: " + error);
    if (!validate_request(snapshot.request.data(), snapshot.request.size(), nullptr) ||
        !cadence_.mark_submitted(frame))
      throw std::runtime_error("invalid observation request");

    const auto encoded = Clock::now();
    transfer(socket_, snapshot.request.data(), snapshot.request.size(), false);
    std::array<unsigned char, kResponseBytes> raw{};
    transfer(socket_, raw.data(), raw.size(), true);
    const auto replied = Clock::now();

    ActionResponse response;
    if (!parse_response(raw.data(), raw.size(), &response) || !cadence_.mark_result(frame, true))
      throw std::runtime_error("invalid Pluto server response");

    const bool applied = apply_action(game, controller_.get(), snapshot, response, &error);
    if (!applied) trace_ << "action_unavailable frame=" << frame << " reason=" << error << '\n';
    cadence_.mark_applied();

    encoding_ += encoded - begin;
    round_trip_ += replied - encoded;
    application_ += Clock::now() - replied;
    ++steps_;
    if (steps_ == 1 || steps_ % 64 == 0) {
      trace_ << "decision seq=" << steps_ << " request_frame=" << frame
             << " apply_frame=" << frame << std::endl;
      if (steps_ % 512 == 0) write_timing();
    }

    if (release_resign_ && frame >= 5760) {
      if (!(response.win <= -0.9f)) {
        low_since_ = -1;
      } else if (low_since_ < 0) {
        low_since_ = frame;
      } else if (frame - low_since_ >= 240) {
        leave_frame_ = frame + 96;
        uint32_t bits;
        std::memcpy(&bits, &response.win, sizeof(bits));
        trace_ << "release_resign_gg since=" << low_since_ << " frame=" << frame
               << " leave=" << leave_frame_ << " responses=" << steps_ << " score_bits="
               << std::hex << std::setw(8) << std::setfill('0') << bits << std::dec << std::endl;
        game->sendText("gg");
      }
    }
  }

  void onEnd(bool won) override {
    write_timing();
    trace_ << "end frame=" << BWAPI::BroodwarPtr->getFrameCount() << " responses=" << steps_
           << " missed_slots=" << cadence_.missed_slots() << " won=" << won << std::endl;
    if (socket_ >= 0) {
      close(socket_);
      socket_ = -1;
    }
  }

 private:
  using Clock = std::chrono::steady_clock;
  std::chrono::duration<double> encoding_{}, round_trip_{}, application_{};

  void write_timing() {
    trace_ << "timing steps=" << steps_ << " encode_s=" << encoding_.count()
           << " round_trip_s=" << round_trip_.count() << " apply_s=" << application_.count()
           << std::endl;
  }

  int socket_ = -1;
  unsigned steps_ = 0;
  inline static thread_local int low_since_ = -1, leave_frame_ = -1;
  inline static thread_local bool release_resign_ = false, left_ = false;
  DecisionCadence cadence_;
  std::unique_ptr<VirtualController> controller_;
  std::ofstream trace_;
};

}  // namespace

extern "C" void gameInit(BWAPI::Game* game) { BWAPI::BroodwarPtr = game; }
extern "C" BWAPI::AIModule* newAIModule() { return new PlutoOpenBWModule; }
