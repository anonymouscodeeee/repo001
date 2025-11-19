with open('./data/filekeys.txt', 'r') as f:
    data = f.read()

data = data.split('\n')

# Take the first k items and create a separate file.
k = 800
split1 = data[:k]
with open('./data/filekeys_split1.txt', 'w') as f:
    for i in split1:
        f.write(i + '\n')

data = data[k:]
# Split the rest into 3 parts.
remaining_count = len(data)
split_size = remaining_count // 3

print(f"Total data size: {len(data) + k}")
print(f"First part (first {k} items): {len(split1)}")
print(f"Remaining data size: {remaining_count}")
print(f"Size of each part: {split_size}")

# Second part
split2 = data[:split_size]
with open('./data/filekeys_split2.txt', 'w') as f:
    for i in split2:
        f.write(i + '\n')

# Third part
split3 = data[split_size:split_size*2]
with open('./data/filekeys_split3.txt', 'w') as f:
    for i in split3:
        f.write(i + '\n')

# Fourth part (handling the remainder)
split4 = data[split_size*2:]
with open('./data/filekeys_split4.txt', 'w') as f:
    for i in split4:
        f.write(i + '\n')

print(f"\nSplitting complete:")
print(f"Second part: {len(split2)} items")
print(f"Third part: {len(split3)} items")
print(f"Fourth part: {len(split4)} items")
print(f"Total: {len(split1) + len(split2) + len(split3) + len(split4)} items")




