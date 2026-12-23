import subprocess
import time

# 将你的程序文件名按顺序放入列表
scripts = [
    "/home/anhl002/dev/python/pinns_pytorch/参数识别2/nrc_q1v1_1.py",
    "/home/anhl002/dev/python/pinns_pytorch/参数识别2/nrc_q1v1_2.py",
    "/home/anhl002/dev/python/pinns_pytorch/参数识别2/nrc_q2v2_1.py",
    "/home/anhl002/dev/python/pinns_pytorch/参数识别2/nrc_q2v2_2.py",
    "/home/anhl002/dev/python/pinns_pytorch/参数识别2/pinn_q1v1_1.py",
    "/home/anhl002/dev/python/pinns_pytorch/参数识别2/pinn_q1v1_2.py",
    "/home/anhl002/dev/python/pinns_pytorch/参数识别2/pinn_q2v2_1.py",
    "/home/anhl002/dev/python/pinns_pytorch/参数识别2/pinn_q2v2_2.py"
]

def run_scripts():
    for script in scripts:
        print(f"[{time.strftime('%H:%M:%S')}] 正在启动: {script}")
        try:
            # shell=True 适合简单的脚本运行
            # check=True 表示如果脚本报错，会抛出异常（你可以根据需要改为 False 让它继续运行下一个）
            subprocess.run(["python", script], check=True)
            print(f"[{time.strftime('%H:%M:%S')}] 完成: {script}\n")
        except subprocess.CalledProcessError as e:
            print(f"错误: {script} 运行失败。跳过并继续下一个...")
        except Exception as e:
            print(f"发生未知错误: {e}")

if __name__ == "__main__":
    run_scripts()
    print("所有程序已运行完毕！")