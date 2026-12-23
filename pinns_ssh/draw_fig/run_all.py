import os
import subprocess
import sys

def run_python_files_in_order(folder_path):
    # 获取所有.py文件
    python_files = [f for f in os.listdir(folder_path) if f.endswith('.py')]
    
    # 按文件名排序（如果需要按特定顺序，可以自定义排序逻辑）
    python_files.sort()
    
    print(f"找到 {len(python_files)} 个Python文件，按顺序运行：")
    
    for file in python_files:
        file_path = os.path.join(folder_path, file)
        print(f"\n运行: {file}")
        print("=" * 50)
        
        try:
            # 使用subprocess运行每个Python文件
            result = subprocess.run([sys.executable, file_path], 
                                   capture_output=True, 
                                   text=True,
                                   check=False)
            
            # 打印输出
            if result.stdout:
                print(f"输出:\n{result.stdout}")
            if result.stderr:
                print(f"错误:\n{result.stderr}")
            
            print(f"返回码: {result.returncode}")
            
        except Exception as e:
            print(f"运行 {file} 时出错: {e}")
    
    print("\n所有文件运行完成！")

if __name__ == "__main__":
    # 设置包含Python文件的文件夹路径
    folder_path = "W:/documents/dev/python/pinns_ssh/draw_fig/code"  # 当前目录，可以修改为你的文件夹路径
    # folder_path = "/path/to/your/folder"
    
    run_python_files_in_order(folder_path)