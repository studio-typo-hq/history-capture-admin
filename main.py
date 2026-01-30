#!/usr/bin/env python3
"""
Face Swap Unified Application - Entry Point

Starts the FastAPI server and opens the browser automatically.
"""

import multiprocessing
import webbrowser
import threading
import socket
import signal
import sys
import os

PORT = 8765


def is_port_in_use(port: int) -> bool:
    """Check if a port is already in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0


def kill_process_on_port(port: int) -> bool:
    """Kill any process using the specified port. Works on macOS/Linux and Windows."""
    import subprocess

    try:
        if sys.platform == 'win32':
            # Windows: use netstat and taskkill
            result = subprocess.run(
                f'netstat -ano | findstr :{port}',
                shell=True, capture_output=True, text=True
            )
            if result.stdout:
                for line in result.stdout.strip().split('\n'):
                    parts = line.split()
                    if len(parts) >= 5 and 'LISTENING' in line:
                        pid = parts[-1]
                        subprocess.run(f'taskkill /F /PID {pid}', shell=True,
                                      capture_output=True)
                        print(f"Killed existing process (PID: {pid}) on port {port}")
                        return True
        else:
            # macOS/Linux: use lsof and kill
            result = subprocess.run(
                ['lsof', '-ti', f':{port}'],
                capture_output=True, text=True
            )
            if result.stdout:
                pids = result.stdout.strip().split('\n')
                for pid in pids:
                    if pid:
                        os.kill(int(pid), signal.SIGKILL)
                        print(f"Killed existing process (PID: {pid}) on port {port}")
                return True
    except Exception as e:
        print(f"Warning: Could not kill process on port {port}: {e}")

    return False


def open_browser():
    """Open browser after a short delay to ensure server is ready."""
    webbrowser.open(f"http://127.0.0.1:{PORT}")


def main():
    """Main entry point."""
    # Required for Windows when packaged with PyInstaller
    multiprocessing.freeze_support()

    # Add the project root to path for imports
    if hasattr(sys, '_MEIPASS'):
        # Running as PyInstaller bundle
        sys.path.insert(0, sys._MEIPASS)
    else:
        # Running in development
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    # Import uvicorn and app here to avoid issues with multiprocessing
    import uvicorn
    from app.main import app

    # Check if port is already in use and kill existing process
    if is_port_in_use(PORT):
        print(f"Port {PORT} is in use. Attempting to free it...")
        kill_process_on_port(PORT)
        import time
        time.sleep(1)  # Give OS time to release the port

    print("=" * 50)
    print("  Face Swap Unified")
    print("=" * 50)
    print()
    print("Starting server...")
    print("Browser will open automatically.")
    print(f"If not, go to: http://127.0.0.1:{PORT}")
    print()
    print("Press Ctrl+C to stop the server.")
    print("=" * 50)

    # Open browser after delay (longer on first run due to model download)
    threading.Timer(5.0, open_browser).start()

    # Run the server with direct app reference (works with PyInstaller)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=PORT,
        log_level="info",
    )


if __name__ == "__main__":
    main()
