import json
from collections import deque

class TreeNode:
    def __init__(self, val = 0):
        self.val = val
        self.left = None
        self.right = None

def build_tree(values):
    if not values or values[0] == "null":
        return None

    root = TreeNode(int(values[0]))

    queue = deque()
    queue.append(root)

    i = 1

    while queue and i < len(values):
        cur = queue.popleft()

        if i < len(values) and values[i] != "null":
            cur.left = TreeNode(values[i])
            queue.append(cur.left)

        i += 1

        if i < len(values) and values[i] != "null":
            cur.right = TreeNode(int(values[i]))
            queue.append(cur.right)

        i += 1


    return root

class Solution:
    def inorder(self, root):
        res = []

        def dfs(node):
            if not node:
                return 

            dfs(node.left)
            res.append(node.val)
            dfs(node.right)


        dfs(root)

        return res

def main():

   
    data = input().split()

    if not data:
        return 

    root = build_tree(data)

    solution = Solution()
    result = solution.inorder(root)

    print(result)

if __name__ == "__main__":
    main90
    