def main():
    n = int(input())

    left = [0] * (n + 1)
    right = [0] * (n + 1)
    val = [0] * (n + 1)


    for i in range(1, n + 1):
        val[i], left[i], right[i] = map(int, input().split())

    def invert(node):
        if node == 0:
            return 

        left[node], right[node] = right[node], left[node]

        invert(left[node])
        invert(right[node])

    invert(1)

    for i in range(1, n + 1):
        print(left[i], right[i])

if __name__ == "__name__":
    main()
