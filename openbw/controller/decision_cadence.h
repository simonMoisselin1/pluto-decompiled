#pragma once

namespace vector_bot {

// Pure game-thread state for one in-flight helper request. A ready response can be
// applied immediately, including on its observation frame. Block mode
// follows Pluto's due-frame arithmetic after late replies. Poll-only mode
// retains the released minimum six frames between requests.
class DecisionCadence {
 public:
  DecisionCadence();
  bool can_submit(int frame, bool helper_ready) const;
  bool mark_submitted(int frame);
  bool mark_result(int frame, bool block_mode);
  bool can_apply(int frame) const;
  void mark_applied();
  void reset();
  bool in_flight() const { return in_flight_; }
  unsigned missed_slots() const { return missed_slots_; }

 private:
  bool in_flight_;
  bool result_ready_;
  int submitted_frame_;
  int next_due_frame_;
  unsigned missed_slots_;
};

}  // namespace vector_bot
