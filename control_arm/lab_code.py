"""Parse a single Python robot command without evaluating user code."""
import ast
import math
from lab_sessions import SessionError


def joint_command(code):
    if not isinstance(code, str) or len(code) > 2000:
        raise SessionError('Enter a short move_joint("joint_name", angle) command', 400)
    try:
        tree = ast.parse(code)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
            raise ValueError()
        call = tree.body[0].value
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != 'move_joint' or len(call.args) != 2 or call.keywords):
            raise ValueError()
        joint = ast.literal_eval(call.args[0])
        angle = ast.literal_eval(call.args[1])
        if not isinstance(joint, str) or type(angle) not in (int, float) or not math.isfinite(angle):
            raise ValueError()
        return joint, angle
    except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
        raise SessionError('Use one command: move_joint("shoulder_pan", 15). Imports, loops and expressions are not supported.', 400)
