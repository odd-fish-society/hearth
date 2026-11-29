// The pool the GPU cases' threads run on, one for the binary: loom's thread
// indices are process-wide and never reused, and the device keys its record
// command pools on them, so every case's workers must be the same ones,
// whatever order the cases run in (an App given no pool makes its own).

#pragma once

#include "loom/loom.h"

namespace hearth::gpu_tests {

	inline void EnsurePool()
	{
		static loom::Pool pool({ .workerCount = 4 });
		(void)pool;
	}

}
