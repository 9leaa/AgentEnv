-- KEYS: session hash, backend load hash. ARGV: epsilon, eligible backends in ring order.
if redis.call('EXISTS', KEYS[1]) == 1 or #ARGV < 2 then
    return false
end

-- Reserve capacity with the same snapshot used to insert the session.
local total = 1
for _, count in ipairs(redis.call('HVALS', KEYS[2])) do
    total = total + tonumber(count)
end
local capacity = math.ceil((1 + tonumber(ARGV[1])) * total / (#ARGV - 1))
for i = 2, #ARGV do
    local backend = ARGV[i]
    local load = tonumber(redis.call('HGET', KEYS[2], backend) or '0')
    if load < capacity then
        redis.call('HSET', KEYS[1], 'backend', backend, 'state', 'Creating', 'epoch', 1)
        redis.call('HINCRBY', KEYS[2], backend, 1)
        return backend
    end
end
return false
