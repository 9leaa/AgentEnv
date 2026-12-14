-- calls, request, inflight, trajectory, session, result; group, message, owner, lease ms
local state = redis.call('HGET', KEYS[2], 'state')
local original = redis.call('HGET', KEYS[2], 'message')
if not state or original ~= ARGV[2] or state == 'done' or redis.call('EXISTS', KEYS[6]) == 1 then
    redis.call('XACK', KEYS[1], ARGV[1], ARGV[2])
    return {'skip'}
end
local pending = redis.call('XPENDING', KEYS[1], ARGV[1], ARGV[2], ARGV[2], 1)
if #pending == 0 then return {'skip'} end
if not redis.call('SET', KEYS[3], ARGV[3], 'NX', 'PX', ARGV[4]) then return {'busy'} end
local epoch = redis.call('HGET', KEYS[5], 'epoch') or '0'
local attempts = redis.call('HINCRBY', KEYS[2], 'attempts', 1)
redis.call('HSET', KEYS[2], 'state', 'running', 'owner', ARGV[3], 'epoch', epoch)
return {'claimed', epoch, attempts, redis.call('HGET', KEYS[2], 'started') or '0'}
