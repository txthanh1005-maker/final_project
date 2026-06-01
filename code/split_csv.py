import os
import csv

def split_dataset():
    input_file = r'C:/Users/Admin/Desktop/HUST/data_science/final_project/code/EV-pro1_forcast.csv'
    train_file = r'C:/Users/Admin/Desktop/HUST/data_science/final_project/code/EV_train.csv'
    val_file = r'C:/Users/Admin/Desktop/HUST/data_science/final_project/code/EV_val.csv'
    test_file = r'C:/Users/Admin/Desktop/HUST/data_science/final_project/code/EV_test.csv'

    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} does not exist.")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            print("Error: The input file is empty.")
            return
            
        data = list(reader)

    total_rows = len(data)
    print(f"Total data rows (excluding header): {total_rows}")

    if total_rows == 0:
        print("Error: No data rows to split.")
        return

    train_end = int(total_rows * 0.7)
    val_end = train_end + int(total_rows * 0.15)

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    def write_csv(filename, header, data):
        with open(filename, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(data)

    write_csv(train_file, header, train_data)
    write_csv(val_file, header, val_data)
    write_csv(test_file, header, test_data)

    print(f"Created EV_train.csv with {len(train_data)} rows.")
    print(f"Created EV_val.csv with {len(val_data)} rows.")
    print(f"Created EV_test.csv with {len(test_data)} rows.")

if __name__ == "__main__":
    split_dataset()
