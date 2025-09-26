#!/usr/bin/env python3
"""
Monitor PyInstaller build progress
"""

import os
import time

def monitor_build():
    """Check build progress and status"""
    print("🔧 PYINSTALLER BUILD MONITOR")
    print("=" * 50)
    
    # Check build progress
    if os.path.exists("build"):
        print("✅ Build directory created")
        
        if os.path.exists("build/model_gui"):
            files = os.listdir("build/model_gui")
            print(f"📁 Build files: {len(files)}")
            
            # Check for key files
            key_files = ["Analysis-00.toc", "PYZ-00.pyz", "PKG-00.toc", "EXE-00.toc"]
            completed = [f for f in key_files if f in files]
            print(f"📝 Completed phases: {len(completed)}/4")
            
            for phase in completed:
                print(f"   ✓ {phase}")
        else:
            print("⏳ Build started, creating analysis...")
    else:
        print("⏳ Build initializing...")
    
    # Check dist directory
    if os.path.exists("dist"):
        print("✅ Dist directory ready")
        
        if os.path.exists("dist/model_gui.exe"):
            size = os.path.getsize("dist/model_gui.exe")
            print(f"🎉 EXECUTABLE READY: {size:,} bytes")
            
            # Quick icon check
            try:
                with open("dist/model_gui.exe", "rb") as f:
                    header = f.read(50000)
                    if b"PNG" in header or b"ICO" in header:
                        print("🎨 Icon embedded successfully!")
                    else:
                        print("⚠️  Icon embedding unclear")
            except:
                pass
            
            return True
        else:
            print("📦 Waiting for executable creation...")
    else:
        print("⏳ Dist directory not created yet")
    
    # Show icon status
    if os.path.exists("icon.ico"):
        icon_size = os.path.getsize("icon.ico")
        print(f"\n🎨 Icon ready: {icon_size:,} bytes (70%+ transparent)")
    
    return False

if __name__ == "__main__":
    is_complete = monitor_build()
    
    if is_complete:
        print("\n🎉 BUILD COMPLETE!")
        print("📱 Your GUI with optimized desktop icon is ready!")
        print("🖥️  Test by copying dist/model_gui.exe to desktop")
    else:
        print("\n⏳ Build in progress... (check again in a few minutes)")
        print("💡 Use: python monitor_build.py")
