function benchmark_lightcomm(mode)
% BENCHMARK_LIGHTCOMM  Compare ten communication protocols with the Python run.
%   Place benchmark_results.json from benchmark_lightcomm.py in this folder.
%   In MATLAB R2016b or later, run:
%       benchmark_lightcomm
%   The ten-row benchmark_results_matlab.csv is written beside this file.
%   To test only the two new rules on a three-node path, run:
%       benchmark_lightcomm('selftest')
%
%   Both implementations use the same configuration, graph and method order.
%   MATLAB generates its own regressors, noise and communication draws with
%   Twister. Python uses PCG64. Compare ensemble statistics across trials.
%   The first eight method indices are unchanged to preserve their seeds.

    if nargin > 0
        if strcmpi(mode, 'selftest')
            testNewProtocols();
            return;
        end
        error('Use benchmark_lightcomm or benchmark_lightcomm(''selftest'').');
    end
    here = fileparts(mfilename('fullpath'));
    methods = {'Full diffusion','Gossip','SCP','STC', ...
               'Event-triggered','Neighbor-subset','Quantized','Accelerated', ...
               'Partial diffusion','Flooding'};
    nMeth = numel(methods);

    jsonPath = fullfile(here, 'benchmark_results.json');
    assert(exist(jsonPath,'file') == 2, ...
        'Place benchmark_results.json next to benchmark_lightcomm.m.');
    J = jsondecode(fileread(jsonPath));
    cfg = J.config;
    assert(isfield(cfg,'partial_components') && isfield(cfg,'flood_max_hops'), ...
        'Regenerate benchmark_results.json with the ten-protocol Python script.');
    cfg.x_true = cfg.x_true(:);
    assert(numel(cfg.x_true) == cfg.M, 'x_true must have M entries.');
    validateattributes(cfg.partial_components, {'numeric'}, ...
        {'scalar','positive','finite','integer'});
    pyNames = fieldnames(J.metrics);
    pyMetrics = cell(1,nMeth);
    for mi = 1:nMeth
        key = matlabNameToField(pyNames,methods{mi});
        pyMetrics{mi} = J.metrics.(key);
    end

    adj = double(toNum(J.graph.adj));                 % N x N, 0/1
    Wm  = double(toNum(J.graph.Wm));                 % Metropolis weights
    el  = double(toNum(J.graph.edge_list));          % 0-based, E x 2
    deg = double(toNum(J.graph.deg));
    beta = J.graph.beta_acc;
    N = cfg.N; M = cfg.M; T = cfg.T; R = cfg.R;

    assert(isequal(size(adj),[N N]), 'adj size mismatch');
    assert(isequal(size(Wm),[N N]),  'Wm size mismatch');
    assert(size(el,2) == 2, 'Expected an E-by-2 edge list.');
    assert(isequal(adj,adj.') && all(diag(adj)==0), 'Invalid undirected graph.');
    assert(all(deg(:)==sum(adj,2)), 'Node degrees disagree with adjacency.');
    assert(max(abs(sum(Wm,2)-1)) < 1e-10, 'Invalid Metropolis weights.');
    edges = el + 1;                                  % MATLAB 1-based
    nE = size(edges,1);

    % One graph is shared by all trials. Count transmissions independently
    % of Python and use the saved flood plan only as a consistency check.
    flood = floodingPlan(adj, cfg.flood_max_hops);
    pyFloodW = double(toNum(J.graph.flood_weights));
    assert(isequal(size(pyFloodW), [N N]) && ...
        max(abs(flood.W(:)-pyFloodW(:))) < 1e-12, ...
        'Flooding weights disagree with benchmark_results.json.');
    assert(flood.hops == J.graph.flood_hops, 'Flooding hop count mismatch.');

    fprintf('=============================================================\n');
    fprintf(' Reproducible benchmark  (MATLAB counterpart of the Python script)\n');
    fprintf('=============================================================\n');
    fprintf(' seed=%d  N=%d  M=%d  T=%d  R=%d  mu=%.3f\n', ...
            cfg.seed,N,M,T,R,cfg.mu);
    fprintf(' Shared graph: |E|=%d, 2|E|/N=%.2f, d_max=%g, d_mean=%.1f\n', ...
            nE, 2*nE/N, max(deg), mean(deg));
    fprintf(' lambda_2=%.4f  lambda_N=%.4f  eps*=%.4f  rho_metro=%.4f  beta_hb=%.4f\n', ...
            J.graph.lambda2, J.graph.lambdaN, J.graph.eps_star, ...
            J.graph.rho_metropolis, beta);

    fprintf(' Flooding: %d hops, %d directed transmissions per round\n', ...
            flood.hops, flood.packets);
    % Spectral checks use a numerical tolerance.
    chk(1) = idcheck('2|E|/N', 2*nE/N, J.graph.two_edges_over_N);
    lambda = sort(eig(diag(deg)-adj));
    lambda2 = lambda(2);
    lambdaN = lambda(end);
    chk(2) = idcheck('lambda_2', lambda2, J.graph.lambda2);
    chk(3) = idcheck('lambda_N', lambdaN, J.graph.lambdaN);
    chk(4) = idcheck('eps*', 2/(lambda2+lambdaN), J.graph.eps_star);
    fprintf(' graph identities: %s\n\n', passfail(all(chk)));

    % ------------------------------------------------------------- simulate
    mseSum  = zeros(T, nMeth);       % accumulated mean MSE (linear)
    packets = zeros(1, nMeth);
    bits    = zeros(1, nMeth);
    ref     = cfg.bits_per_real * M;     % 32M bits for a full-precision packet

    for r = 0:(R-1)
        % All ten protocols see the same data in each trial.
        rng(cfg.seed + 1000*r, 'twister');
        if cfg.local_rank_deficient
            U = zeros(T, N, M);
            for k = 1:N
                U(:, k, mod(k-1, M)+1) = randn(T, 1);
            end
        else
            U = randn(T, N, M);
        end
        V = cfg.sigma_v * randn(T, N);

        for mi = 1:nMeth
            % One independent communication generator per (trial, method).
            rng(cfg.seed + 10000*r + 100*(mi-1), 'twister');
            out = simulate(methods{mi}, U, V, adj, Wm, edges, flood, beta, cfg);
            mseSum(:, mi) = mseSum(:, mi) + out.mse / R;
            packets(mi)   = packets(mi) + out.packets;
            bits(mi)      = bits(mi)    + out.bits;
        end
    end

    denom = R * T * N;
    Rpkt  = packets / denom;
    Rcomm = bits / (denom * ref);
    MSEdB = zeros(1,nMeth);
    Tconv = zeros(1,nMeth);
    for mi = 1:nMeth
        lin = mseSum(:, mi);
        t0  = floor((1 - cfg.steady_frac) * T);
        MSEdB(mi) = 10*log10(mean(lin(t0+1:end)));
        Tconv(mi) = convergenceRound(lin, cfg);
    end

    % --------------------------------------------------------------- output
    fprintf('%-19s %9s %9s %11s %9s\n', ...
            'protocol','R_pkt','R_comm','MSE(dB)','T_conv');
    fprintf('-------------------------------------------------------------\n');
    for mi = 1:nMeth
        fprintf('%-19s %9.2f %9.3f %11.1f %9g\n', ...
                methods{mi}, Rpkt(mi), Rcomm(mi), MSEdB(mi), Tconv(mi));
    end
    fprintf('\n');

    % Check fixed transmission counts and actual bit-normalized payloads.
    fixed = {'Full diffusion','Gossip','Neighbor-subset','Quantized', ...
             'Accelerated','Partial diffusion','Flooding'};
    fprintf(' Deterministic rates vs Python:\n');
    ratesOK = true;
    for mi = 1:nMeth
        if any(strcmp(methods{mi}, fixed))
            py = pyMetrics{mi};
            ok = abs(Rpkt(mi)-py.packets_per_node_round) < 1e-9 && ...
                 abs(Rcomm(mi)-py.bit_normalized_rate) < 1e-9;
            fprintf('   %-19s %s\n', methods{mi}, passfail(ok));
            ratesOK = ratesOK && ok;
        end
    end
    if ~ratesOK
        warning('Fixed rates disagree with the supplied Python results.');
    end

    % Compare independent ensemble statistics. A missing crossing is NaN.
    fprintf('\n Python vs MATLAB (independent random draws):\n');
    fprintf('%-19s | %-17s | %-17s | %10s | %8s\n', ...
            'protocol','Python MSE/Tconv','MATLAB MSE/Tconv','abs dMSE','abs dT');
    dMSE = zeros(1,nMeth);
    dT = nan(1,nMeth);
    for mi = 1:nMeth
        py = pyMetrics{mi};
        pyT = py.convergence_rounds;
        if isempty(pyT)
            pyT = NaN;
        end
        dMSE(mi) = abs(MSEdB(mi)-py.steady_mse_db);
        dT(mi) = abs(Tconv(mi)-pyT);
        fprintf('%-19s | %9.4f / %5g | %9.4f / %5g | %10.4f | %8g\n', ...
                methods{mi},py.steady_mse_db,pyT,MSEdB(mi),Tconv(mi),dMSE(mi),dT(mi));
    end
    [maxMSE,iMSE] = max(dMSE);
    fprintf(' Max absolute MSE difference: %.6f dB (%s)\n', maxMSE, methods{iMSE});
    valid = find(isfinite(dT));
    if ~isempty(valid)
        [maxT,j] = max(dT(valid));
        fprintf(' Max absolute T_conv difference: %g rounds (%s, %d/%d comparable)\n', ...
                maxT, methods{valid(j)}, numel(valid), nMeth);
    else
        fprintf(' No pair of finite convergence times.\n');
    end

    % ------------------------------------------------------------- CSV file
    csvPath = fullfile(here, 'benchmark_results_matlab.csv');
    [fid,msg] = fopen(csvPath, 'w');
    assert(fid ~= -1, 'Cannot open results CSV: %s', msg);
    closeFile = onCleanup(@() fclose(fid));
    fprintf(fid, 'protocol,packets_per_node_round,bit_normalized_rate,steady_mse_db,convergence_rounds\n');
    for mi = 1:nMeth
        tcText = '';
        if isfinite(Tconv(mi))
            tcText = sprintf('%d',Tconv(mi));
        end
        fprintf(fid, '%s,%.6f,%.6f,%.4f,%s\n', ...
                methods{mi}, Rpkt(mi), Rcomm(mi), MSEdB(mi), tcText);
    end
    clear closeFile;
    fprintf('\n wrote %s\n', csvPath);
    fprintf('=============================================================\n');
end

% =========================================================================
% One Monte-Carlo trial for one protocol.
% =========================================================================
function out = simulate(method, U, V, adj, Wm, edges, flood, beta, cfg)
    N = cfg.N; M = cfg.M; T = cfg.T;
    mu = cfg.mu;
    dIdx = 1:(N+1):(N*N);                 % linear indices of the diagonal
    eyeM = eye(N) > 0;
    X = zeros(N, M);
    combPrev = [];
    lastTx = -cfg.keepalive_et * ones(N,1);
    mse = zeros(T,1);
    packets = 0;
    bits = 0;
    ref = cfg.bits_per_real * M;
    bits_q = cfg.quant_B * M;
    isQ = strcmp(method,'Quantized');
    isAcc = strcmp(method,'Accelerated');
    isPartial = strcmp(method,'Partial diffusion');
    isFlood = strcmp(method,'Flooding');
    if isPartial
        width = cfg.partial_components;
        nBlocks = ceil(M/width);
    end
    isSCP = strcmp(method,'SCP');
    isSTC = strcmp(method,'STC');
    nE = size(edges,1);

    for t = 1:T
        u = reshape(U(t,:,:),N,M);                       % N x M
        y = u * cfg.x_true + V(t,:)';                % N x 1
        err = y - sum(u .* X, 2);                    % N x 1
        PSI = X + mu * (u .* err);                   % adaptation (implicit expansion)
        s = sum((PSI - X).^2, 2);                    % innovation magnitude

        off = false(N,N);
        switch method
            case {'Full diffusion','Accelerated','Quantized','Partial diffusion'}
                off = adj > 0;
            case 'Flooding'
                % No single-hop mask. The flood plan accounts for every hop.
                off = false(N,N);
            case 'Gossip'
                e = edges(randi(nE), :);
                off(e(1), e(2)) = true;
                off(e(2), e(1)) = true;
            case 'SCP'
                gam = rand(N,1) < cfg.p_scp;
                off = (adj > 0) & repmat(gam', N, 1);
            case 'STC'
                p = cfg.p_min_stc + (cfg.p_max_stc - cfg.p_min_stc) ...
                    * s ./ (s + cfg.kappa_stc);
                gam = rand(N,1) < p;
                off = (adj > 0) & repmat(gam', N, 1);
            case 'Event-triggered'
                t0 = t - 1;                          % Python's 0-based t
                keepalive = (t0 - lastTx) >= cfg.keepalive_et;
                gam = (s > cfg.delta_et) | keepalive;
                lastTx(gam) = t0;
                off = (adj > 0) & repmat(gam', N, 1);
            case 'Neighbor-subset'
                for k = 1:N
                    nbrs = find(adj(k,:) > 0);
                    mk = max(1, ceil(cfg.neighbor_subset_frac * numel(nbrs)));
                    perm = randperm(numel(nbrs), mk);
                    off(k, nbrs(perm)) = true;
                end
            otherwise
                error('unknown method: %s', method);
        end

        if isQ
            Z = quantize(PSI, cfg.quant_B, cfg.quant_delta);
        else
            Z = PSI;
        end

        if isSCP || isSTC
            % Receiver-specific cached default (main-paper SCP/STC definition).
            % Xhat(i,j,:) is the latest value node i received from neighbour j;
            % initialised to x_j(0)=0 and refreshed only on successful receipt.
            if t == 1
                Xhat = zeros(N, N, M);
            end
            for jj = 1:N
                recv = find(off(:, jj));             % receivers of node jj
                if ~isempty(recv)
                    Xhat(recv, jj, :) = repmat(reshape(Z(jj,:),1,1,M), ...
                                              numel(recv),1,1);
                end
            end
            Zuse = Xhat;                             % N x N x M
            for ii = 1:N
                Zuse(ii, ii, :) = reshape(PSI(ii,:),1,1,M);        % own unquantised self-loop
            end
            combRaw = zeros(N, M);
            for ii = 1:N
                for jj = 1:N
                    if Wm(ii, jj) ~= 0
                        combRaw(ii, :) = combRaw(ii, :) + Wm(ii, jj) * squeeze(Zuse(ii, jj, :)).';
                    end
                end
            end
        elseif isPartial
            % Python block t % n_blocks corresponds to mod(t-1,nBlocks).
            % Unsent coordinates keep the current local adaptation.
            first = 1 + mod(t-1,nBlocks)*width;
            block = first:min(first+width-1,M);
            combRaw = PSI;
            combRaw(:,block) = Wm * PSI(:,block);
        elseif isFlood
            % Equal weights over unique sources reached in this round.
            combRaw = flood.W * PSI;
        else
            % Silent-link weight absorbed by the self-loop; own unquantized
            % PSI is used on the diagonal in the combination step.
            mask = eyeM | off;
            A = Wm .* double(mask);
            rowSum = sum(A, 2);                      % BEFORE the diagonal fix
            % A(dIdx) is a 1-by-N row vector (linear diagonal indexing), while
            % (1 - rowSum) is N-by-1. Transpose so the shapes match; otherwise
            % implicit expansion builds an N-by-N right-hand side and the
            % assignment fails (MATLAB R2016b and later).
            A(dIdx) = A(dIdx) + (1 - rowSum).';
            d = diag(A);                             % AFTER the diagonal fix
            combRaw = A * Z + d .* (PSI - Z);
        end

        if isAcc
            if isempty(combPrev)
                comb = combRaw;
            else
                comb = combRaw + beta * (combRaw - combPrev);
            end
            combPrev = combRaw;
        else
            comb = combRaw;
        end
        X = comb;

        if isFlood
            npkt = flood.packets;
        else
            npkt = nnz(off);
        end
        if isPartial
            % The final block can be shorter when width does not divide M.
            payload = cfg.bits_per_real * numel(block);
        elseif isQ
            payload = bits_q;
        else
            payload = ref;
        end
        packets = packets + npkt;
        bits = bits + npkt * payload;
        mse(t) = mean(sum((X - cfg.x_true').^2, 2));
    end

    out.mse = mse;
    out.packets = packets;
    out.bits = bits;
end

% =========================================================================
% Multi-hop dissemination with duplicate suppression (one LMS round).
% Row i indexes the receiver, column j indexes the original source.
% Every new item is sent to all neighbors once. Duplicate arrivals still
% count as transmissions, but only first arrivals are forwarded.
% =========================================================================
function plan = floodingPlan(adj, maxHops)
    % JSON null represents unrestricted dissemination.
    if isempty(maxHops) || (isscalar(maxHops) && isnan(maxHops))
        maxHops = Inf;
    else
        validateattributes(maxHops,{'numeric'},{'scalar','integer','nonnegative'});
    end
    links = double(adj ~= 0);
    degree = sum(links,2);
    seen = logical(eye(size(links,1)));
    frontier = seen;
    plan.packets = 0;
    plan.hops = 0;
    while ~all(seen(:)) && plan.hops < maxHops
        if ~any(frontier(:))
            error('Flooding stalled before reaching every node. Check the graph.');
        end
        plan.packets = plan.packets + degree.' * sum(frontier,2);
        arrived = (links * double(frontier)) > 0;
        frontier = arrived & ~seen;
        seen = seen | frontier;
        plan.hops = plan.hops + 1;
    end
    plan.W = bsxfun(@rdivide, double(seen), sum(seen,2));
end

% =========================================================================
% Dithered uniform quantization, B bits per component, with saturation.
% =========================================================================
function Q = quantize(v, B, delta)
    dither = rand(size(v));
    idx = floor(v / delta + dither);
    lo = -(2^(B-1));
    hi =  (2^(B-1)) - 1;
    Q = min(max(idx, lo), hi) * delta;
end

% =========================================================================
% First sustained crossing, matching convergence_round in the Python file.
% At the horizon use the available suffix of the window.
% =========================================================================
function tc = convergenceRound(mseLin, cfg)
    w = cfg.smooth_win;
    target = 10^(cfg.mse_target_db/10);
    padded = [repmat(mseLin(1), w-1, 1); mseLin(:)];
    sm = conv(padded, ones(w,1)/w, 'valid');         % length T
    ok = sm <= target;
    tc = NaN;                                        % Python None
    L = numel(ok);
    for t = 1:L
        if ok(t) && all(ok(t:min(t+w-1, L)))
            tc = t;
            return;
        end
    end
end

% =========================================================================
% Small helpers.
% =========================================================================
function a = toNum(x)
    if iscell(x)
        a = cell2mat(cellfun(@double, x, 'UniformOutput', false));
    else
        a = x;
    end
end

function f = matlabNameToField(names, label)
    % jsondecode may replace spaces or hyphens in the human-readable keys.
    key = lower(regexprep(label,'[^a-zA-Z0-9]',''));
    matches = strcmpi(regexprep(names,'[^a-zA-Z0-9]',''),key);
    if nnz(matches) ~= 1
        error('Missing or ambiguous Python metric for %s. Regenerate the JSON.',label);
    end
    f = names{find(matches,1)};
end

function ok = idcheck(name, got, want)
    ok = abs(got - want) < 1e-6;
    fprintf('   %-10s = %10.6f  (JSON %10.6f)  %s\n', ...
            name, got, want, passfail(ok));
end

function s = passfail(ok)
    if ok
        s = 'PASS';
    else
        s = 'FAIL';
    end
end

% =========================================================================
% Exact checks on a three-node path. No JSON, RNG or files are used.
% =========================================================================
function testNewProtocols()
    adj = [0 1 0; 1 0 1; 0 1 0];
    W = [2 1 0; 1 1 1; 0 1 2]/3;
    edges = [1 2; 2 3];
    flood = floodingPlan(adj,[]);
    assert(flood.hops == 2 && flood.packets == 10, 'Incorrect flood count.');
    assert(max(abs(flood.W(:)-1/3)) < 1e-12, 'Incorrect full flood weights.');
    one = floodingPlan(adj,1);
    W1 = [1/2 1/2 0; 1/3 1/3 1/3; 0 1/2 1/2];
    assert(one.hops == 1 && one.packets == 4 && ...
        max(abs(one.W(:)-W1(:))) < 1e-12, 'Incorrect one-hop flood.');
    zero = floodingPlan(adj,0);
    assert(zero.packets == 0 && isequal(zero.W,eye(3)), 'Incorrect zero-hop flood.');

    % An impulse at node 1 excites the first and last coordinates.
    % Round 1 mixes the first block, round 2 the last, round 3 the first.
    cfg.N = 3; cfg.T = 3; cfg.mu = 1; cfg.partial_components = 2;
    cfg.keepalive_et = 10; cfg.bits_per_real = 32; cfg.quant_B = 4;
    V = zeros(3,3);
    V(1,1) = 1;
    for M = [4 3]
        cfg.M = M;
        cfg.x_true = zeros(M,1);
        U = zeros(3,3,M);
        U(1,1,[1 M]) = 1;
        pd = simulate('Partial diffusion',U,V,adj,W,edges,flood,0,cfg);
        fl = simulate('Flooding',U,V,adj,W,edges,flood,0,cfg);
        v = [1;0;0];
        a = W*v;
        b = W*a;
        expected = [sum(a.^2)+1; 2*sum(a.^2); sum(b.^2)+sum(a.^2)]/3;
        assert(max(abs(pd.mse-expected)) < 1e-12, 'Partial diffusion MSE mismatch.');
        assert(pd.packets == 12 && pd.bits == 4*32*(M+2), 'Partial payload mismatch.');
        assert(max(abs(fl.mse-2/9)) < 1e-12, 'Flooding MSE mismatch.');
        assert(fl.packets == 30 && fl.bits == 30*32*M, 'Flood payload mismatch.');
    end
    fprintf('PASS: Partial diffusion and Flooding self-tests.\n');
end
