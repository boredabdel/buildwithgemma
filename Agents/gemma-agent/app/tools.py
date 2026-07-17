import ast
import operator
import os
import platform
import sys
from datetime import datetime

# ==========================================
# SAFE ARITHMETIC EVALUATOR
# ==========================================

# Supported operators for the math evaluator
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

def eval_expr(expr: str):
    """Parses and safely evaluates a mathematical expression without eval()."""
    def _eval(node):
        if isinstance(node, ast.Num):  # python < 3.8
            return node.n
        elif isinstance(node, ast.Constant):  # python >= 3.8
            return node.value
        elif isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            return OPERATORS[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            return OPERATORS[type(node.op)](operand)
        else:
            raise TypeError(f"Unsupported node type: {type(node).__name__}")
    
    node = ast.parse(expr, mode='eval').body
    return _eval(node)


# ==========================================
# TOOL DEFINITIONS (ADK COMPATIBLE)
# ==========================================

def calculate(expression: str) -> dict:
    """Safely evaluates a basic mathematical expression.

    Args:
        expression: The arithmetic expression to evaluate (e.g. '2 + 2 * 3' or '2**8').

    Returns:
        A dictionary containing either the successful result or an error message.
    """
    try:
        expr = expression.strip()
        result = eval_expr(expr)
        return {"status": "success", "expression": expr, "result": result}
    except Exception as e:
        return {"status": "error", "message": f"Failed to evaluate expression: {str(e)}"}


def get_current_datetime() -> dict:
    """Returns the current local date and time.

    Returns:
        A dictionary containing the current timestamp and local time formatted.
    """
    now = datetime.now()
    return {
        "status": "success",
        "iso_timestamp": now.isoformat(),
        "formatted": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": now.strftime("%A")
    }


def get_system_info() -> dict:
    """Returns basic system and operating system environment information.

    Returns:
        A dictionary with operating system, architecture, and Python version details.
    """
    return {
        "status": "success",
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python_version": sys.version
    }


# ==========================================
# SANDBOX FILE SYSTEM TOOLS
# ==========================================

# Sandbox directory path: Agents/gemma-agent/sandbox
SANDBOX_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "sandbox")
)

def _ensure_sandbox():
    if not os.path.exists(SANDBOX_DIR):
        os.makedirs(SANDBOX_DIR)


def write_sandbox_file(filename: str, content: str) -> dict:
    """Writes a text file inside the sandboxed directory.

    Args:
        filename: The name of the file to write (e.g. 'notes.txt'). No subdirectories allowed.
        content: The content to write into the file.

    Returns:
        A dictionary indicating success or failure.
    """
    # Clean the filename to prevent directory traversal
    clean_filename = os.path.basename(filename)
    if not clean_filename or clean_filename in (".", ".."):
        return {"status": "error", "message": "Invalid filename."}
        
    _ensure_sandbox()
    filepath = os.path.join(SANDBOX_DIR, clean_filename)
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return {
            "status": "success", 
            "filename": clean_filename, 
            "bytes_written": len(content.encode("utf-8"))
        }
    except Exception as e:
        return {"status": "error", "message": f"Failed to write file: {str(e)}"}


def read_sandbox_file(filename: str) -> dict:
    """Reads a text file from the sandboxed directory.

    Args:
        filename: The name of the file to read (e.g. 'notes.txt'). No subdirectories allowed.

    Returns:
        A dictionary containing the file content or an error.
    """
    clean_filename = os.path.basename(filename)
    filepath = os.path.join(SANDBOX_DIR, clean_filename)
    if not os.path.exists(filepath):
        return {"status": "error", "message": f"File '{clean_filename}' not found."}
        
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        return {"status": "success", "filename": clean_filename, "content": content}
    except Exception as e:
        return {"status": "error", "message": f"Failed to read file: {str(e)}"}


def list_sandbox_files() -> dict:
    """Lists all files stored inside the sandboxed directory.

    Returns:
        A dictionary containing a list of filenames.
    """
    _ensure_sandbox()
    try:
        files = os.listdir(SANDBOX_DIR)
        # Filter out directories to only list files
        files = [f for f in files if os.path.isfile(os.path.join(SANDBOX_DIR, f))]
        return {"status": "success", "files": files}
    except Exception as e:
        return {"status": "error", "message": f"Failed to list files: {str(e)}"}
