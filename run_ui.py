#!/usr/bin/env python3
"""
Launcher script for the RAG Chat Interface
"""

import subprocess
import sys
import os

def main():
    """Run the Streamlit UI interface"""
    
    # Change to the src directory
    src_path = os.path.join(os.path.dirname(__file__), "src")
    
    # Run streamlit
    cmd = [
        sys.executable, "-m", "streamlit", "run", 
        "streamlit/ui_interface.py",
        "--server.port", "8600",
        "--server.address", "localhost"
    ]
    
    print("🚀 Starting RAG Chat Interface...")
    print("📱 Open your browser to: http://localhost:8600")
    print("⏹️  Press Ctrl+C to stop the server")
    
    try:
        subprocess.run(cmd, cwd=src_path)
    except KeyboardInterrupt:
        print("\n👋 Shutting down RAG Chat Interface...")

if __name__ == "__main__":
    main()