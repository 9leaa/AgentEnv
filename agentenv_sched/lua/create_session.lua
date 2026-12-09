-- KEYS: session hash, backend load hash, trajectory. ARGV: epsilon, creator, eligible backends in ring order.
if redis.call('EXISTS', KEYS[1]) == 1 or redis.call('HEXISTS', KEYS[3], 'state') == 1 or #ARGV < 3 then
    return false
end

-- Reserve capacity with the same snapshot used to insert the session. Only the candidates count:
-- with isolation pools, another pool's load must not raise this pool's capacity.
local total = 1
for i = 3, #ARGV do
    total = total + tonumber(redis.call('HGET', KEYS[2], ARGV[i]) or '0')
end
local capacity = math.ceil((1 + tonumber(ARGV[1])) * total / (#ARGV - 2))
for i = 3, #ARGV do
    local backend = ARGV[i]
    local load = tonumber(redis.call('HGET', KEYS[2], backend) or '0')
    if load < capacity then
        redis.call('HSET', KEYS[1], 'backend', backend, 'state', 'Creating', 'epoch', 1)
        if ARGV[2] ~= '' then redis.call('HSET', KEYS[1], 'creator', ARGV[2]) end
        redis.call('HINCRBY', KEYS[2], backend, 1)
        return backend
    end
end
return false
