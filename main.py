import os
import sys

def main():
    print("启动多Agent协同图像处理系统...")
    os.system(f"{sys.executable} -m streamlit run src/ui/dashboard.py --server.headless=true")

if __name__ == "__main__":
    main()
