import shutil
import os

def clear_database_if_command(cmd: str):
    if cmd.strip().lower() == "lol":
        # Remove FAISS index directory
        if os.path.exists("faiss_index"):
            shutil.rmtree("faiss_index")
            print(" FAISS index directory cleared.")
        else:
            print("ℹ FAISS index directory does not exist.")

        # Remove processed files tracking
        if os.path.exists("processed.txt"):
            os.remove("processed.txt")
            print(" Processed files record cleared.")
        else:
            print("ℹ Processed files record does not exist.")

        print(" Entire database cleared.")
    else:
        print("No action taken. To clear database, type 'lol'.")

if __name__ == "__main__":
    user_input = input("Enter command to clear database: ")
    clear_database_if_command(user_input)
