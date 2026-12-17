import sys

from inference import run_inference
from trainer import train_network


def clear_console():
    print("\033[2J\033[H", end="")


def main():
    last_message = ""
    while True:
        clear_console()
        if last_message:
            print(last_message)
            print("-" * 30)

        print("================================")
        print("  GESTURE RECOGNITION CONTROL")
        print("================================")
        print("1. Train the network")
        print("2. Run live inference")
        print("3. Exit")

        choice = input("Select a menu item (1-3): ").strip()

        if choice == "1":
            last_message = train_network()
        elif choice == "2":
            last_message = run_inference()
        elif choice == "3":
            clear_console()
            print("[INFO] Exiting the program.")
            sys.exit(0)
        else:
            last_message = "[ERROR] Invalid choice. Enter a number from 1 to 3."


if __name__ == "__main__":
    main()
