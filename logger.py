import os
from datetime import datetime


class Logger:
    def __init__(self, output_dir, log_time=True, log_file_name="logs.txt"):
        self.log_file_path = os.path.join(output_dir, log_file_name)
        self.log_time = log_time

    def log(self, text, print_to_console=True):
        prefix = f"{datetime.now().strftime('%d.%m.%Y %H:%M:%S')}\t" if self.log_time else ""
        line = f"{prefix}{text}\n"
        with open(self.log_file_path, "a", encoding="utf-8") as file:
            file.write(line)
        if print_to_console:
            print(line, end="")
