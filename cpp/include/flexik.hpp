// FlexIK C++ bindings: include this header to get every type. Everything but
// this file is generated from the Rust bridge code in cpp/src/ (see
// cpp/build.rs).

#pragma once

#include <stdexcept>
#include <string>
#include <utility>

#include "flexik/Error.hpp"
#include "flexik/ErrorKind.hpp"
#include "flexik/ForwardKinematicsWorkspace.hpp"
#include "flexik/KeypointObservationList.hpp"
#include "flexik/KinematicTree.hpp"
#include "flexik/Mat3.hpp"
#include "flexik/ObservationSequence.hpp"
#include "flexik/OrthographicViewXY.hpp"
#include "flexik/PinholeCamera.hpp"
#include "flexik/Projection.hpp"
#include "flexik/Quat.hpp"
#include "flexik/SequentialSolver.hpp"
#include "flexik/SingleFrameSolver.hpp"
#include "flexik/SolverConfig.hpp"
#include "flexik/SolverResult.hpp"
#include "flexik/SolverResultIterator.hpp"
#include "flexik/SolverResultList.hpp"
#include "flexik/State.hpp"
#include "flexik/Vec2.hpp"
#include "flexik/Vec3.hpp"
#include "flexik/free_functions.hpp"

namespace flexik {

/// A `flexik::Error` thrown by `unwrap`.
class Exception : public std::runtime_error {
 public:
  Exception(ErrorKind kind, const std::string& message)
      : std::runtime_error(message), kind_(kind) {}

  ErrorKind kind() const { return kind_; }

 private:
  ErrorKind kind_;
};

/// The value of a fallible call's `result`, or throws its error as a
/// `flexik::Exception`. For example,
/// `auto tree = flexik::unwrap(flexik::KinematicTree::from_json_file(path));`
template <typename T>
T unwrap(diplomat::result<T, std::unique_ptr<Error>> result) {
  if (result.is_ok()) {
    return std::move(*std::move(result).ok());
  }
  std::unique_ptr<Error> error = *std::move(result).err();
  throw Exception(error->kind(), error->message());
}

}  // namespace flexik
