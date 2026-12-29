#pragma once

#include <stddef.h>
#include <stdint.h>

namespace vector_bot {

static const uint32_t kWireGrid = 128;
static const uint32_t kMaxUnits = 768;
static const size_t kRequestHeaderBytes = 48;
static const size_t kResponseBytes = 40;
static const size_t kHelloFixedBytes = 144;

// TPM5 and TPM6 can return a four-byte selection on demand after a normal 40-byte
// response. Only parse_response and parse_reselection decode wire bytes.
struct Reselection {
  uint8_t kind = 0;
  uint8_t argument = 0;
  uint16_t slot = 0;
};

struct ActionResponse {
  int64_t kind;
  int64_t argument;
  int64_t position;
  int64_t unit;
  float win;
  float log_probability;
  Reselection backup = {};
  bool can_reselect = false;
};

inline bool retryable_ability(const ActionResponse& a) {
  return a.kind == 14 && a.argument >= 175 && a.argument <= 184;
}
inline bool retryable_click(const ActionResponse& a) {
  return a.kind == 7 && a.argument == 0 && a.position == -1 &&
         a.unit >= 0 && a.unit < kMaxUnits - 1;
}

size_t request_size(uint32_t units);
bool validate_request(const unsigned char* bytes, size_t size, uint32_t* units);
bool parse_response(const unsigned char* bytes, size_t size, ActionResponse* response);
bool parse_reselection(const unsigned char* bytes, size_t size,
                       const unsigned char* request, size_t request_size_bytes,
                       ActionResponse* response);
bool parse_hello(const unsigned char* bytes, size_t size, uint32_t* arm_bytes,
                 uint32_t* mask_flags = nullptr);

}  // namespace vector_bot
