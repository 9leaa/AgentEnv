-- calls, request, trajectory, request index; group, limit, fingerprint, traj, turn, code, deadline, call ID
local fp = redis.call('HGET', KEYS[2], 'fp')
if fp then
    if fp ~= ARGV[3] then return 'conflict' end
    return redis.call('HGET', KEYS[2], 'state')
end
local state = redis.call('HGET', KEYS[3], 'state')
if state then return state end
local turn = tonumber(ARGV[5])
local last = tonumber(redis.call('HGET', KEYS[3], 'turn') or '0')
if turn <= last then return 'result_expired' end
if turn ~= last + 1 then return 'turn_out_of_order' end
local groups = redis.call('XINFO', 'GROUPS', KEYS[1])
for _, group in ipairs(groups) do
    local values = {}
    for i = 1, #group, 2 do values[group[i]] = group[i + 1] end
    if values.name == ARGV[1] and (not values.lag or values.lag + values.pending >= tonumber(ARGV[2])) then
        return 'backpressure'
    end
end
local id = redis.call('XADD', KEYS[1], '*',
    'traj', ARGV[4], 'turn', ARGV[5], 'code', ARGV[6], 'deadline_ms', ARGV[7], 'call_id', ARGV[8])
redis.call('HSET', KEYS[2], 'fp', ARGV[3], 'state', 'queued', 'message', id, 'deadline_ms', ARGV[7])
redis.call('SADD', KEYS[4], KEYS[2])
return 'queued'
