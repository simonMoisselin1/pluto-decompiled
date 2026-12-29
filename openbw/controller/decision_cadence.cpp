#include "decision_cadence.h"

namespace vector_bot {

DecisionCadence::DecisionCadence()
    : in_flight_(false), result_ready_(false), submitted_frame_(-1), next_due_frame_(0),
      missed_slots_(0) {}

bool DecisionCadence::can_submit(int frame, bool helper_ready) const {
  return frame >= 0 && helper_ready && !in_flight_ &&
         (submitted_frame_ < 0 ? frame % 6 == 0 :
                                 frame >= next_due_frame_);
}

bool DecisionCadence::mark_submitted(int frame) {
  if (in_flight_ || frame < 0 ||
      (submitted_frame_ < 0 && frame % 6 != 0) ||
      (submitted_frame_ >= 0 && frame < next_due_frame_)) return false;
  in_flight_ = true;
  result_ready_ = false;
  submitted_frame_ = frame;
  next_due_frame_ = frame + 6;
  return true;
}

bool DecisionCadence::mark_result(int frame, bool block_mode) {
  if (!in_flight_ || result_ready_ || frame < submitted_frame_) return false;
  const int elapsed = frame - submitted_frame_;
  if (elapsed > 6) missed_slots_ += static_cast<unsigned>((elapsed - 1) / 6);
  if (block_mode && elapsed > 1) next_due_frame_ = frame + 5;
  result_ready_ = true;
  return true;
}

bool DecisionCadence::can_apply(int frame) const {
  return in_flight_ && result_ready_ && frame >= submitted_frame_;
}

void DecisionCadence::mark_applied() {
  in_flight_ = false;
  result_ready_ = false;
}

void DecisionCadence::reset() {
  mark_applied();
  submitted_frame_ = -1;
  next_due_frame_ = 0;
  missed_slots_ = 0;
}

}  // namespace vector_bot
