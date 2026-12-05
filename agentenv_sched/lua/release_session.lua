-- KEYS: session hash, backend load hash.
if ARGV[1] and (redis.call('HGET', KEYS[1], 'creator') ~= ARGV[1] or
                redis.call('HGET', KEYS[1], 'state') ~= 'Creating') then
    return 0
end
local backend = redis.call('HGET', KEYS[1], 'backend')
if not backend then
    return 0
end
redis.call('DEL', KEYS[1])
local load = redis.call('HINCRBY', KEYS[2], backend, -1)
if load == 0 then
    redis.call('HDEL', KEYS[2], backend)
end
return 1
