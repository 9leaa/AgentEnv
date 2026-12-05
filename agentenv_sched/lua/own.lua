-- request, inflight, session; owner, action, epoch or lease ms
if redis.call('GET', KEYS[2]) ~= ARGV[1] or redis.call('HGET', KEYS[1], 'owner') ~= ARGV[1] then
    return 0
end
if ARGV[2] == 'renew' then
    return redis.call('PEXPIRE', KEYS[2], ARGV[3])
end
if ARGV[2] == 'retry' then
    redis.call('HSET', KEYS[1], 'last_error', ARGV[3])
    return redis.call('DEL', KEYS[2])
end
local epoch = redis.call('HGET', KEYS[3], 'epoch') or '0'
if epoch ~= ARGV[3] or redis.call('HGET', KEYS[3], 'state') ~= 'Active' then return 0 end
local old = redis.call('HGET', KEYS[1], 'epoch')
if ARGV[2] == 'bind' then
    redis.call('HSET', KEYS[1], 'epoch', epoch)
    return 1
end
if old ~= epoch then return 0 end
redis.call('HSET', KEYS[1], 'started', 1, 'epoch', epoch)
redis.call('HINCRBY', KEYS[1], 'runs', 1)
return 1
