import tempfile
from pathlib import Path
import subprocess

def test():
    with tempfile.TemporaryDirectory() as tmpdir:
        work_dir = Path(tmpdir)
        init_sh = work_dir / "init.sh"
        with open(init_sh, "w") as f:
            f.write("#!/bin/bash\n# Generate a file\nmkdir -p /usr\necho 'hello from docker' > /usr/stock.log\n")
            
        print(f"Running docker in {work_dir}")
        # To persist /usr to our tmpdir, we must create work_dir/usr and mount it to /usr
        usr_dir = work_dir / "usr"
        usr_dir.mkdir(parents=True, exist_ok=True)
        
        # Windows absolute paths
        v_workspace = f"{work_dir.absolute()}:/workspace"
        v_usr = f"{usr_dir.absolute()}:/usr"
        
        cmd = [
            "docker", "run", "--rm",
            "-v", v_workspace,
            "-v", v_usr,
            "-w", "/workspace",
            "ubuntu", "bash", "init.sh"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        
        stock_log = usr_dir / "stock.log"
        if stock_log.exists():
            print("SUCCESS! File contents:", stock_log.read_text())
        else:
            print("FAILED! File not found.")

if __name__ == "__main__":
    test()
