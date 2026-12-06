import runpy
import traceback
import pprint

from dataclasses import is_dataclass, fields

import numpy as np


def inspect_value(value, depth=0):

    if depth > 5:
        return str(type(value))

    if isinstance(value, np.ndarray):

        return {
            "shape": value.shape,
            "dtype": str(value.dtype),
            "finite": bool(np.isfinite(value).all())
        }

    if isinstance(value, dict):

        return {
            str(k): inspect_value(v, depth + 1)
            for k, v in value.items()
        }

    if is_dataclass(value) and not isinstance(value, type):

        return {
            f.name: inspect_value(
                getattr(value, f.name),
                depth + 1
            )
            for f in fields(value)
        }

    if isinstance(value, (list, tuple)):

        if len(value) > 20:
            return {
                "type": type(value).__name__,
                "length": len(value)
            }

        return [
            inspect_value(v, depth + 1)
            for v in value
        ]

    if isinstance(
        value,
        (str, int, float, bool, type(None))
    ):
        return value

    if isinstance(value, np.generic):
        return value.item()

    return str(type(value))


try:

    runpy.run_module(
        "tests.head_builder.test_end_to_end",
        run_name="__main__"
    )

except Exception as exc:

    print("\n" + "=" * 70)
    print("HEAD BUILDER FAILURE DIAGNOSTICS")
    print("=" * 70)

    print("ERROR TYPE:", type(exc).__name__)
    print("ERROR MESSAGE:", str(exc))

    tb = exc.__traceback__

    while tb is not None:

        frame = tb.tb_frame

        filename = frame.f_code.co_filename

        if filename.endswith("builder.py"):

            print("\nFILE:", filename)
            print("FUNCTION:", frame.f_code.co_name)
            print("LINE:", tb.tb_lineno)

            print("\n=== LOCAL VARIABLES ===")

            for name, value in frame.f_locals.items():

                if name in ("self", "bundle"):
                    continue

                print("\nVARIABLE:", name)

                pprint.pprint(
                    inspect_value(value),
                    width=100,
                    sort_dicts=False
                )

        tb = tb.tb_next

    print("\n=== ORIGINAL TRACEBACK ===")

    traceback.print_exc()

    print("=" * 70)

    raise SystemExit(1)
