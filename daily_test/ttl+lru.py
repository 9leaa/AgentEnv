import time 
import heapq

class Node:
    def __init__(self, key = 0, value = 0, expire_at = 0, version =0 ):
        self.key = key
        self.value = value
        self.expire_at = expire_at
        self.version = version

        self.prev = None
        self.next = None

class LRUCacheTTl:

    def __init__(self, capacity: int):
        self.capacity = capacity

        self.cache = {}  #key - Node

        #按过期时间排序的小跟堆
        self.expire_heap = []

        #全局版本号
        self.version = 0

        #双向链表虚拟头尾节点
        self.head = Node()
        self.tail = Node()

        self.head.next = self.tail
        self.tail.prev = self.head


    #只管链表的操作
    def remove(self, node: Node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def add_to_tail(self, node: Node):
        prev = self.tail.prev

        prev.next = node
        node.prev = prev

        node.next = self.tail
        self.tail.prev = node

    def move_to_tail(self, node: Node):
        self.remove(node)
        self.add_to_tail(node)

    #清理已经过期的数据

    def clean_expired(self, now: float):
        while self.expire_heap:
            expire_at, version, key = self.expire_heap[0]

            if expire_at > now:
                break

            #取出已经过期的记录
            heapq.heappop(self.expire_heap)

            node = self.cache.get(key)

            if node is None:
                continue

            #这个是旧版的TTL
            if node.version != version:
                continue

            #当前节点确实过期
            self.remove(node)
            del self.cache[key]

    def rebuild_heap(self):
        self.expire_heap = [
            (node.expire_at, node.version, node.key) for node in self.cache.values()  
        ]
        heapq.heapify(self.expire_heap)

    def maybe_rebuild_heap(self):
        if len(self.expire_heap) > 2 * len(self.cache) + 10:
            self.rebuild_heap()



    def get(self, key: int) -> int:
        node = self.cache.get(key)

        if node is None:
            return -1

        now = time.monotonic()

        #过期
        if now >= node.expire_at:
            self.remove(node)
            del self.cache[key]

            self.maybe_rebuild_heap()
            return -1

        #存在
        self.move_to_tail(node)

        return node.value

    def put(self, key: int, value: int, ttl: float) -> None:

        now = time.monotonic()

        #清理已经过期的数据
        self.clean_expired(now)

        #ttl <= 0,认为过期
        if ttl <= 0:
            if key in self.cache:
                node = self.cache[key]
                self.remove(node)
                del self.cache[key]

            self.maybe_rebuild_heap()

            return 

        expire_at = now + ttl

        #每次put都生成新的版本号
        self.version += 1

        #key 已经存在
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            node.expire_at = expire_at
            node.version = self.version

            self.move_to_tail(node)

        #key 不存在

        else:
            node = Node(key, value, expire_at, self.version)

            self.cache[key] = node
            self.add_to_tail(node)

        #不论原先是否存在，都压入ttl进小根堆
        heapq.heappush(
            self.expire_heap, 
            (
                expire_at,
                self.version,
                key
            )
        )

        #容量超限
        if len(self.cache) > self.capacity:
            old = self.head.next
            self.remove(old)
            del self.cache[old.key]

        self.maybe_rebuild_heap()