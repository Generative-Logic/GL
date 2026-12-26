/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../memory.hpp"
#include <algorithm>
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "admission_memory_fixture.hpp"
#include "demand_built_rule_registry_fixture.hpp"

#include "../memory_infra/unary_composition.hpp"
#include "../prover.hpp"
#include "../inference/join_firing.hpp"
#include <string>

namespace {
    int64_t addIntegrationDemand(gl::tests::ProverFixture& engine,const std::string& graph="13",
        const std::string& scope="main") {
        auto& memory=engine.body;
        const std::string marked="(in2[u_14,marker,u_"+graph+"])";
        const auto key=gl::mintTemplateKey(((memory).templateInterner),((memory).nameMap),marked,scope);
        gl::Instruction instruction;
        instruction.data.push_back(gl::LogicalEntity("atomic",{},marked,3));
        instruction.markedGoal=marked;
        gl::IntegrationEntry entry;
        entry.instruction=gl::encodeInstruction(instruction,((memory).valueInterner));
        ((((memory).overallHashMemory)).admissionMapIntegration).assignRun(key,{entry});
        return key;
    }

    std::string installChain(gl::tests::ProverFixture& engine, const std::vector<std::string>& premises,
        const std::string& head, const std::string& scope = "main", const std::vector<int>& levels = {}) {
        const std::string proof=gl::ImplicationBuilder::reconstructImplicationFullBind(premises,head);
        auto& arena=gl::scratchArenas().forSlot(gl::scratchArenas().slotCount()-1);
        gl::ScratchScope frame(arena);
        gl::StrSpan chain[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS],
            remaining[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS], installedHead;
        int chainCount=0,remainingCount=0;
        engine.hashRuleInstaller.decomposeImplicationForInstall(gl::StrSpan(proof),arena,chain,chainCount,installedHead,remaining,remainingCount);
        engine.hashRuleInstaller.addToHashMemory(chain,chainCount,installedHead,remaining,remainingCount,engine.body,
            gl::JoinRuleStore::kPoolAll,levels.data(),static_cast<int32_t>(levels.size()),
            gl::StrSpan(proof),engine.parameters.maxIterationNumberVariable,
            engine.parameters.standardMaxSecondaryNumber,false,engine.parameters.minNumOperatorsKey,
            gl::StrSpan("implication",11),true,gl::StrSpan(proof),gl::StrSpan(scope));
        return proof;
    }

    std::string installUnary(gl::tests::ProverFixture& engine, const std::string& premise,
        const std::string& head, const std::string& scope = "main", const std::vector<int>& levels = {}) {
        return installChain(engine,{premise},head,scope,levels);
    }

    bool containsUnary(gl::tests::ProverFixture& engine, const std::string& premise,
        const std::string& head, const std::string& scope="main") {
        const auto& store=((engine.body).lbMemory).unaryComposition;
        for(int32_t i=0;i<store.ruleInfo.size();++i) {
            const auto info=store.ruleInfo[i];
            if(((engine.body).ruleInterner).decode(info.premise)==premise
                && ((engine.body).ruleInterner).decode(info.head)==head
                && ((engine.body).nameMap).decode(info.scope)==scope)return true;
        }
        return false;
    }

    int64_t registerGoal(gl::tests::ProverFixture& engine, const std::string& goal,
        const std::string& scope="main") {
        auto& names=((engine.body).nameMap);
        const int64_t key=gl::packStatementKey(names.encode(goal),names.encode(scope));
        ((engine.body).intToBeProved).insertSorted(key,-1);
        return key;
    }

    void depositGoal(gl::tests::ProverFixture& engine, const std::string& goal) {
        const int levels[]={0};
        engine.statementMemory.addExprToMemoryBlock(gl::StrSpan(goal),engine.body,0,2,levels,1,
            gl::TransientOrigin{true,gl::OriginTag::taskFormulation,nullptr,0},-1,-1,gl::StrSpan("main",4),false);
    }

    bool knownMain(gl::tests::ProverFixture& engine, const char* statement) {
        return gl::lookupStatementFlags(((engine.body).intKnownStatements),((engine.body).nameMap),
            gl::StrSpan(statement),gl::StrSpan("main",4))!=nullptr;
    }
}

TEST(unary_composition, complete_producer_chain_matching_preserves_every_premise) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{1 << 22, 1 << 18});
    gl::ScratchArena arena(&manager);
    const std::string first="(=[y,u_a])", second="!(P[x,y,u_n])";
    const gl::StrSpan premises[]={gl::StrSpan(first),gl::StrSpan(second)};
    gl::ScratchString chain,head;
    gl::normalizeCompositionChain(arena,premises,2,gl::StrSpan("(H[x,y,u_f])"),chain,head);
    ASSERT_EQ(std::string(chain.data(),chain.size()),"(=[1,u_a])\n!(P[2,1,u_n])");
    const auto joined=gl::joinCompositionPremises(arena,premises,2);
    ASSERT_EQ(std::string(joined.data(),joined.size()),first+"\n"+second);
    const auto match=gl::composeImplicationChain(arena,premises,2,gl::StrSpan("(H[x,y,u_f])"),
        gl::StrSpan("(H[q,p,u_f])"),gl::StrSpan("(G[q,p,u_g])"),chain,head);
    ASSERT_TRUE(match==gl::UnaryCompositionMatch::matched);
    ASSERT_EQ(std::string(chain.data(),chain.size()),"(=[1,u_a])\n!(P[2,1,u_n])");
    ASSERT_EQ(std::string(head.data(),head.size()),"(G[2,1,u_g])");
    for(const auto& incompatible : {"(H[q,q,u_f])","!(H[q,p,u_f])","(H[u_x,p,u_f])","(H[q,p,u_other])"}) {
        ASSERT_TRUE(gl::composeImplicationChain(arena,premises,2,gl::StrSpan("(H[x,y,u_f])"),
            gl::StrSpan(incompatible),gl::StrSpan("(G[q,p,u_g])"),chain,head)==gl::UnaryCompositionMatch::incompatible);
    }
    const gl::StrSpan extra[]={gl::StrSpan("(P[x,y,z])",10),gl::StrSpan(second)};
    ASSERT_TRUE(gl::composeImplicationChain(arena,extra,2,gl::StrSpan("(H[x,y,u_f])"),
        gl::StrSpan("(H[q,p,u_f])"),gl::StrSpan("(G[q,p,u_g])"),chain,head)==gl::UnaryCompositionMatch::incompatible);
}

// A chain at the storage cap of a rule is normalized, joined and composed
// like a short one (D-1107): 64 premises of 21
// fresh names each and a head of 21 more fill the normalization's whole
// capacity of 1,365 names; 64 premises over the head's 21 names compose with
// a consumer of that head.
TEST(unary_composition, a_producer_chain_of_sixty_four_premises_composes) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{1 << 22, 1 << 18});
    gl::ScratchArena arena(&manager);
    constexpr int kPremises = gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
    constexpr int kArity = gl::ExecutionParameters::MAX_ARITY;
    const auto atom = [](const std::string& op, const std::string& prefix, int first) {
        std::string text = "(" + op + "[";
        for (int i = 0; i < kArity; ++i) text += (i > 0 ? "," : "") + prefix + std::to_string(first + i);
        return text + "])";
    };
    const auto lines = [](const gl::ScratchString& text) {
        const std::string s(text.data(), text.size());
        return static_cast<int>(std::count(s.begin(), s.end(), '\n')) + 1;
    };

    std::vector<std::string> freshTexts;
    for (int k = 0; k < kPremises; ++k) freshTexts.push_back(atom("P", "v", k * kArity));
    std::vector<gl::StrSpan> fresh;
    for (const std::string& text : freshTexts) fresh.emplace_back(text);
    const std::string freshHead = atom("H", "v", kPremises * kArity);
    gl::ScratchString chain, head;
    gl::normalizeCompositionChain(arena, fresh.data(), kPremises, gl::StrSpan(freshHead), chain, head);
    ASSERT_EQ(lines(chain), kPremises);
    ASSERT_EQ(std::string(chain.data(), chain.size()).rfind("(P[1,2,", 0), static_cast<std::size_t>(0));
    const std::string headText(head.data(), head.size());
    ASSERT_EQ(headText.substr(headText.size() - 7), std::string(",1365])"));
    std::size_t joinedLength = kPremises - 1;
    for (const std::string& text : freshTexts) joinedLength += text.size();
    ASSERT_EQ(static_cast<std::size_t>(gl::joinCompositionPremises(arena, fresh.data(), kPremises).size()),
        joinedLength);

    std::vector<std::string> portTexts;
    for (int k = 0; k < kPremises; ++k) portTexts.push_back(atom("P" + std::to_string(k), "v", 0));
    std::vector<gl::StrSpan> ports;
    for (const std::string& text : portTexts) ports.emplace_back(text);
    const auto match = gl::composeImplicationChain(arena, ports.data(), kPremises,
        gl::StrSpan(atom("H", "v", 0)), gl::StrSpan(atom("H", "w", 0)), gl::StrSpan(atom("G", "w", 0)),
        chain, head);
    ASSERT_TRUE(match == gl::UnaryCompositionMatch::matched);
    ASSERT_EQ(lines(chain), kPremises);
    ASSERT_EQ(std::string(head.data(), head.size()).rfind("(G[1,2,3,", 0), static_cast<std::size_t>(0));
}

TEST(unary_composition, multipremise_producer_requires_demand_in_all_arrival_orders) {
    std::vector<int> order={0,1,2};
    do {
        gl::tests::ProverFixture engine(std::string("Peano"));
        const std::vector<std::string> premises={"(=[1,u_12])","(=[2,u_10])"};
        const std::string expected="(=[1,u_12])\n(=[2,u_10])";
        bool demanded=false;
        for(const int step:order) {
            if(step==0)installChain(engine,premises,"(in2[2,1,u_11])");
            if(step==1)installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])");
            if(step==2){addIntegrationDemand(engine);demanded=true;}
            engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
            if(!demanded)ASSERT_FALSE(containsUnary(engine,expected,"(in2[2,1,u_13])"));
        }
        ASSERT_TRUE(containsUnary(engine,expected,"(in2[2,1,u_13])"));
        const int count=((engine.body).lbMemory).unaryComposition.rules.count();
        engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
        ASSERT_EQ(((engine.body).lbMemory).unaryComposition.rules.count(),count);
        for(int i=0;i<((engine.body).lbMemory).unaryComposition.ruleInfo.size();++i) {
            const auto rule=((engine.body).lbMemory).unaryComposition.ruleInfo[i];
            if(rule.premiseCount>1)ASSERT_EQ(((engine.body).lbMemory).unaryComposition.consumerDemands.lookup(i+1),0);
        }
    }while(std::next_permutation(order.begin(),order.end()));
}

TEST(unary_composition, multipremise_consumer_and_sibling_sources_do_not_join) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    installUnary(engine,"(in2[1,2,u_10])","(in2[1,2,u_11])");
    installChain(engine,{"(in2[1,2,u_11])","(=[1,u_12])"},"(in2[1,2,u_13])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_10])","(in2[1,2,u_13])"));
    auto& names=((engine.body).nameMap);
    const auto main=names.encode("main");
    const std::string left=names.decode(names.encodePush(main,"left"));
    const std::string right=names.decode(names.encodePush(main,"right"));
    installChain(engine,{"(=[1,u_12])","(=[2,u_10])"},"(in2[2,1,u_15])",left);
    installUnary(engine,"(in2[1,2,u_15])","(in2[1,2,u_13])",right);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_FALSE(containsUnary(engine,"(=[1,u_12])\n(=[2,u_10])","(in2[2,1,u_13])",right));
}

TEST(unary_composition, demanded_closure_stops_cycles) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    addIntegrationDemand(engine,"11");addIntegrationDemand(engine,"12");
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])");
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    installUnary(engine,"(in2[1,2,u_13])","(in2[1,2,u_11])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])"));
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_13])","(in2[1,2,u_12])"));
    const auto& store=((engine.body).lbMemory).unaryComposition;
    ASSERT_EQ(store.rules.count(),6);
    ASSERT_TRUE(store.pending.empty());
    ASSERT_EQ(((((engine.body).overallHashMemory)).admissionMapIntegration).count(),3);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_EQ(store.rules.count(),6);
}

TEST(unary_composition, matching_demand_is_required_in_either_arrival_order) {
    for(bool demandFirst:{false,true})for(bool reverse:{false,true}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        if(demandFirst)addIntegrationDemand(engine);
        installUnary(engine,reverse?"(in2[1,2,u_12])":"(in2[1,2,u_11])",
            reverse?"(in2[1,2,u_13])":"(in2[1,2,u_12])");
        installUnary(engine,reverse?"(in2[1,2,u_11])":"(in2[1,2,u_12])",
            reverse?"(in2[1,2,u_12])":"(in2[1,2,u_13])");
        engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
        if(!demandFirst){
            ASSERT_EQ(((engine.body).lbMemory).unaryComposition.rules.count(),2);
            ASSERT_EQ(((engine.body).lbMemory).unaryComposition.generated.count(),0);
            addIntegrationDemand(engine,"99");
            engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
            ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])"));
            addIntegrationDemand(engine);
            engine.unaryMemory.wakeUnaryCompositionDemands(engine.body);
            ASSERT_TRUE(!((engine.body).lbMemory).unaryComposition.pending.empty());
            engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
        }
        ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])"));
        const int count=((engine.body).lbMemory).unaryComposition.rules.count();
        engine.unaryMemory.wakeUnaryCompositionDemands(engine.body);
        ASSERT_TRUE(((engine.body).lbMemory).unaryComposition.pending.empty());
        engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
        ASSERT_EQ(((engine.body).lbMemory).unaryComposition.rules.count(),count);
    }
}

TEST(unary_composition, cnfe_head_matching_promotes_only_the_witness) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    gl::UnaryRuleMemory unarySources(engine.definitions);
    gl::StrReplacement mapping[gl::ExecutionParameters::MAX_ARITY];int32_t count=0;gl::StrSpan witness;
    const std::string headText="(in2[i,j,u_13])",demandText="(in2[u_14,marker,u_13])";
    ASSERT_TRUE(unarySources.matchUnaryAdmissionHead(gl::StrSpan(headText),
        gl::StrSpan(demandText),mapping,count,witness));
    ASSERT_EQ(std::string(witness.ptr,witness.len),"j");
    ASSERT_EQ(count,2);
    ASSERT_EQ(std::string(mapping[0].key.ptr,mapping[0].key.len),"i");
    ASSERT_EQ(std::string(mapping[0].value.ptr,mapping[0].value.len),"u_14");
    ASSERT_EQ(std::string(mapping[1].value.ptr,mapping[1].value.len),"marker");
    for(const auto& head:std::vector<std::string>{"(in2[i,j,u_12])","!(in2[i,j,u_13])",
        "(in2[i,u_j,u_13])","(in2[i,i,u_13])","(in2[i,j,k])","(in2[u_14,i,j])"})
        ASSERT_FALSE(unarySources.matchUnaryAdmissionHead(gl::StrSpan(head),
            gl::StrSpan("(in2[u_14,marker,u_13])"),mapping,count,witness));
    for(const auto& demand:std::vector<std::string>{"(in2[u_14,u_marker,u_13])",
        "(in2[marker,marker,u_13])","(in[u_14,marker])"})
        ASSERT_FALSE(unarySources.matchUnaryAdmissionHead(gl::StrSpan("(in2[i,j,u_13])"),
            gl::StrSpan(demand),mapping,count,witness));
}

TEST(unary_composition, consumer_index_rejects_wrong_demands_and_incompatible_scopes) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    const auto wrong=addIntegrationDemand(engine,"99");
    ASSERT_FALSE(engine.unaryMemory.indexUnaryCompositionDemand(engine.body,1,wrong));
    const auto demand=addIntegrationDemand(engine);
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionDemand(engine.body,1,demand));
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionDemand(engine.body,1,demand));
    const auto& state=((engine.body).lbMemory).unaryComposition;
    ASSERT_EQ(state.consumerDemands.runLen(state.consumerDemands.lookup(1)),1);
    auto& names=((engine.body).nameMap);
    const auto left=names.encodePush(gl::NameMap::MAIN_ID,"left");
    const auto right=names.encodePush(gl::NameMap::MAIN_ID,"right");
    const std::string leftScope=names.decode(left),rightScope=names.decode(right);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])",rightScope);
    const auto scoped=addIntegrationDemand(engine,"12",leftScope);
    ASSERT_FALSE(engine.unaryMemory.indexUnaryCompositionDemand(engine.body,2,scoped));
}

TEST(unary_composition, demand_scope_must_be_comparable_to_the_composed_scope) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    auto& names=((engine.body).nameMap);
    const std::string left=names.decode(names.encodePush(gl::NameMap::MAIN_ID,"left"));
    const std::string right=names.decode(names.encodePush(gl::NameMap::MAIN_ID,"right"));
    addIntegrationDemand(engine,"13",left);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])",right);
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])",right));
    addIntegrationDemand(engine,"13",right);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])",right));
}

TEST(unary_composition, removed_and_reintroduced_demand_wakes_new_producers) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ((((engine.body).overallHashMemory)).admissionMapIntegration).resetToFresh();
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(((engine.body).lbMemory).unaryComposition.observedDemands.empty());
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])"));
    addIntegrationDemand(engine);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])"));
}

TEST(unary_composition, either_rule_arrival_order_produces_the_composition) {
    for(bool reverse:{false,true}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        addIntegrationDemand(engine);
        installUnary(engine,reverse ? "(in2[1,2,u_12])":"(in2[1,2,u_11])",
            reverse ? "(in2[1,2,u_13])":"(in2[1,2,u_12])");
        engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
        installUnary(engine,reverse ? "(in2[1,2,u_11])":"(in2[1,2,u_12])",
            reverse ? "(in2[1,2,u_12])":"(in2[1,2,u_13])");
        engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
        ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])"));
    }
}

TEST(unary_composition, closure_flushes_all_generated_rules_before_readers_resume) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine,"31");
    for(int i=0;i<20;++i)
        installUnary(engine,"(in2[1,2,u_"+std::to_string(11+i)+"])",
            "(in2[1,2,u_"+std::to_string(12+i)+"])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_EQ(((engine.body).ruleStagingArmDepth),0);
    ASSERT_TRUE(gl::ruleStagings().slotIsEmpty(gl::HashRuleIndex::currentGenSlot()));
    for(int i=0;i<20;++i)
        ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_"+std::to_string(11+i)+"])",
            "(in2[1,2,u_"+std::to_string(31)+"])") );
    ASSERT_EQ(((((engine.body).overallHashMemory)).originals).count(),39);
    // The generated rules alone enter the local and the new local pool.
    const auto poolOwnerCount=[&engine](int32_t pool) {
        const gl::JoinRuleStore& store=((engine.body).joinRules);
        std::vector<int64_t> owners;
        for(int32_t i=0;i<store.rules.size();++i)
            if(store.inPool(store.rules[i],pool)) owners.push_back(store.rules[i].owner);
        std::sort(owners.begin(),owners.end());
        return static_cast<int32_t>(std::unique(owners.begin(),owners.end())-owners.begin());
    };
    ASSERT_EQ(poolOwnerCount(gl::JoinRuleStore::kPoolLocal),19);
    ASSERT_EQ(poolOwnerCount(gl::JoinRuleStore::kPoolNewLocal),19);
    ASSERT_TRUE(((engine.body).lbMemory).unaryComposition.pending.empty());
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_EQ(((((engine.body).overallHashMemory)).originals).count(),39);
    ASSERT_EQ(((engine.body).ruleStagingArmDepth),0);
    ASSERT_TRUE(gl::ruleStagings().slotIsEmpty(gl::HashRuleIndex::currentGenSlot()));
}

TEST(unary_composition, joins_use_deepest_comparable_scope) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    addIntegrationDemand(engine,"14");
    auto& names=((engine.body).nameMap);
    const auto main=names.encode("main");
    const auto left=names.encodePush(main,"left");
    const auto right=names.encodePush(main,"right");
    const std::string leftName=names.decode(left),rightName=names.decode(right);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])","main",{1});
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])",leftName,{2});
    installUnary(engine,"(in2[1,2,u_13])","(in2[1,2,u_14])",rightName,{3});
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])",leftName));
    ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])","main"));
    ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_14])",rightName));
}

TEST(unary_composition, removal_rebuilds_from_roots_without_cyclic_support) {
    for (const bool multiple : {false,true}) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    addIntegrationDemand(engine,"11");addIntegrationDemand(engine,"12");
    std::vector<std::string> premises={"(in2[1,2,u_11])"};
    if(multiple)premises.push_back("(=[1,u_20])");
    const std::string expected=premises[0]+(multiple?"\n"+premises[1]:"");
    const std::string first=installChain(engine,premises,"(in2[1,2,u_12])");
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    installUnary(engine,"(in2[1,2,u_13])","(in2[1,2,u_11])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    gl::LbArena arena(&gl::staticMemory());
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::ColdHashSet<gl::BytesKeyStore> visited(&arena,&dirty);
    engine.hashRuleInstaller.removeRuleFromHashMemory(engine.body,gl::JoinRuleStore::kPoolAll,
        gl::StrSpan(first),gl::StrSpan("main",4),visited);
    engine.hashRuleInstaller.finishRuleRemovals(engine.body,arena);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_FALSE(containsUnary(engine,expected,"(in2[1,2,u_13])"));
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_11])"));
    }
}

TEST(unary_composition, admission_transfer_preserves_instruction_and_both_arrival_orders) {
    for(bool demandFirst:{false,true}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.ban_disintegration=false;
        auto& memory=engine.body;
        const std::string marked="(in2[u_14,marker,u_13])";
        const auto key=gl::mintTemplateKey(((memory).templateInterner),((memory).nameMap),marked,"main");
        gl::Instruction instruction;
        instruction.data.push_back(gl::LogicalEntity("atomic",{},marked,3));
        instruction.markedGoal=marked;
        gl::IntegrationEntry entry;
        entry.instruction=gl::encodeInstruction(instruction,((memory).valueInterner));
        const auto before=gl::Codec<gl::IntegrationEntry>::serialize(entry);
        if(demandFirst)((((memory).overallHashMemory)).admissionMapIntegration).assignRun(key,{entry});
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])");
        engine.unaryIntegrationProcessor.drainUnaryComposition(memory, memory.sameIterationInternalMail);
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        if(!demandFirst)((((memory).overallHashMemory)).admissionMapIntegration).assignRun(key,{entry});
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        int64_t algebraKey=0;
        ASSERT_TRUE(gl::lookupTemplateKey(((memory).templateInterner),((memory).nameMap),
            gl::StrSpan("(in2[14,marker,11])"),gl::StrSpan("main",4),algebraKey));
        ASSERT_TRUE(algebraKey!=0);
        ASSERT_TRUE(((((memory).overallHashMemory)).admissionMap).lookup(algebraKey)!=0);
        const int row=((((memory).overallHashMemory)).admissionMapIntegration).lookup(key);
        ASSERT_TRUE(before==gl::Codec<gl::IntegrationEntry>::serialize(
            ((((memory).overallHashMemory)).admissionMapIntegration).recordAt(row,0)));
        const int demands=((((memory).overallHashMemory)).admissionMap).count();
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        ASSERT_EQ(((((memory).overallHashMemory)).admissionMap).count(),demands);
        const gl::WitnessAdmissionMetrics fits{engine.parameters.maxIterationNumberVariable,1};
        const gl::WitnessAdmissionMetrics tooDeep{engine.parameters.maxIterationNumberVariable+1,1};
        ASSERT_TRUE(engine.admissionMemory.isAdmittedIncludingAncestors(memory,gl::StrSpan("(in2[14,w,11])"),
            gl::StrSpan("w"),gl::StrSpan("(in2[14,marker,11])"),gl::StrSpan("main"),&fits,false));
        ASSERT_FALSE(engine.admissionMemory.isAdmittedIncludingAncestors(memory,gl::StrSpan("(in2[14,w,11])"),
            gl::StrSpan("w"),gl::StrSpan("(in2[14,marker,11])"),gl::StrSpan("main"),&tooDeep,false));
    }
}

TEST(unary_composition, admission_transfer_walk_skips_only_unchanged_key_sets) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    engine.parameters.ban_disintegration=false;
    auto& memory=engine.body;
    auto& store=((memory).lbMemory).unaryComposition;
    const auto transferred=[&](const char* text) {
        int64_t key=0;
        return gl::lookupTemplateKey(((memory).templateInterner),((memory).nameMap),
                gl::StrSpan(text),gl::StrSpan("main",4),key)
            && key!=0 && ((((memory).overallHashMemory)).admissionMap).lookup(key)!=0;
    };
    const std::string first=installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(memory, memory.sameIterationInternalMail);
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    ASSERT_EQ(store.admissionTransfers.count(),0);
    // A demand arriving after a walk is transferred by the next call.
    addIntegrationDemand(engine);
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    ASSERT_TRUE(transferred("(in2[14,marker,11])"));
    const int32_t receipts=store.admissionTransfers.count();
    ASSERT_TRUE(receipts>0);
    // Unchanged key sets: the recorded epochs stand and nothing changes.
    const int32_t demands=((((memory).overallHashMemory)).admissionMap).count();
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    ASSERT_EQ(store.admissionTransfers.count(),receipts);
    ASSERT_EQ(((((memory).overallHashMemory)).admissionMap).count(),demands);
    ASSERT_TRUE(store.transferWalked);
    ASSERT_EQ(store.transferDemandEpoch,
        ((((memory).overallHashMemory)).admissionMapIntegration).inner().insertEpoch());
    ASSERT_EQ(store.transferRuleEpoch,store.rules.insertEpoch());
    // A rule arriving after a walk meets the standing demand.
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(memory, memory.sameIterationInternalMail);
    ASSERT_FALSE(transferred("(in2[14,marker,12])"));
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    ASSERT_TRUE(transferred("(in2[14,marker,12])"));
    // A closure rebuild clears the receipts; the next call walks again.
    engine.unaryMemory.forgetUnaryImplication(memory,gl::StrSpan(first),gl::StrSpan("main"));
    engine.unaryIntegrationProcessor.drainUnaryComposition(memory, memory.sameIterationInternalMail);
    ASSERT_EQ(store.admissionTransfers.count(),0);
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    ASSERT_TRUE(store.admissionTransfers.count()>0);
}

TEST(unary_composition, independent_support_survives_generated_owner_rebuild) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    const std::string first=installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])");
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])");
    engine.unaryMemory.forgetUnaryImplication(engine.body,gl::StrSpan(first),gl::StrSpan("main"));
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])"));
    ASSERT_TRUE(((((engine.body).overallHashMemory)).originals).count()>0);
}

TEST(unary_composition, supporting_level_variants_remain_distinct) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])","main",{3});
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])","main",{5});
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])","main",{7});
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    std::set<std::vector<int32_t>> supports;
    const auto& store=((engine.body).lbMemory).unaryComposition;
    for(int i=0;i<store.ruleInfo.size();++i) {
        const auto rule=store.ruleInfo[i];
        if(((engine.body).ruleInterner).decode(rule.premise)!="(in2[1,2,u_11])"
            || ((engine.body).ruleInterner).decode(rule.head)!="(in2[1,2,u_13])")continue;
        const auto key=store.rules.keyAt(i+1);
        int32_t count;std::memcpy(&count,key.ptr+12,4);
        std::vector<int32_t> levels(count);std::memcpy(levels.data(),key.ptr+16,count*4);
        supports.insert(levels);
    }
    ASSERT_TRUE((supports==std::set<std::vector<int32_t>>{{3,5},{3,7}}));
}

TEST(unary_composition, scope_cleanup_retires_only_scoped_support) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    auto& names=((engine.body).nameMap);
    const auto child=names.encodePush(names.encode("main"),"composition_child");
    const std::string scope=names.decode(child);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])");
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])",scope);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])",scope));
    engine.body.wipeSubtree(child);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])",scope));
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])"));
}

TEST(unary_composition, admission_payload_keeps_numeric_placeholder_and_fixed_arguments) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    engine.parameters.ban_disintegration=false;
    auto& memory=engine.body;
    const int level=0;
    engine.statementMemory.addExprToMemoryBlock(gl::StrSpan("(=[21,22])"),memory,0,1,&level,1,
        gl::TransientOrigin{true,gl::OriginTag::taskFormulation,nullptr,0},-1,-1,gl::StrSpan("main"),false);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])");
    const std::string marked="(in2[u_repl_lev_4_4,marker,u_13])";
    const auto key=gl::mintTemplateKey(((memory).templateInterner),((memory).nameMap),marked,"main");
    gl::Instruction instruction;
    instruction.data.push_back(gl::LogicalEntity("atomic",{},marked,3));instruction.markedGoal=marked;
    gl::IntegrationEntry entry;entry.instruction=gl::encodeInstruction(instruction,((memory).valueInterner));
    ((((memory).overallHashMemory)).admissionMapIntegration).assignRun(key,{entry});
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    int64_t algebra=0;
    ASSERT_TRUE(gl::lookupTemplateKey(((memory).templateInterner),((memory).nameMap),
        gl::StrSpan("(in2[repl_lev_4_4,marker,11])"),gl::StrSpan("main"),algebra));
    const auto value=((((memory).overallHashMemory)).admissionMap).recordAt(
        ((((memory).overallHashMemory)).admissionMap).lookup(algebra),0);
    ASSERT_EQ(value.key.size(),size_t(1));
    ASSERT_TRUE(((memory).valueInterner).decode(value.key[0]).find("marker")==std::string::npos);
    std::set<std::string> fixed;
    for(auto id:value.remainingArgs)fixed.insert(((memory).valueInterner).decode(id));
    ASSERT_TRUE((fixed==std::set<std::string>{"11","repl_lev_4_4"}));
    ASSERT_TRUE(gl::tests::AdmissionMemoryFixture::isAdmitted(engine.admissionMemory, memory,gl::StrSpan("(in2[repl_lev_4_4,it_0_lev_0_1,11])"),
        gl::StrSpan("it_0_lev_0_1"),gl::StrSpan("(in2[repl_lev_4_4,marker,11])"),gl::StrSpan("main")));
}

// Composing two unary rules that share a premise records the composed rule in
// the unary memory and adds no statement.
TEST(unary_composition, shared_premise_composition_adds_no_statement) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])");
    installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    const int statements=((engine.body).intEncodedStatements).size();
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])"));
    ASSERT_EQ(((engine.body).intEncodedStatements).size(),statements);
}

TEST(unary_composition, admission_transfer_rejects_invalid_patterns) {
    const std::vector<std::string> heads={
        "(in2[1,2,u_12])", "!(in2[1,2,u_13])", "(in2[1,u_w,u_13])",
        "(in2[1,1,u_13])", "(in2[1,2,3])", "(in2[u_14,1,2])"};
    for(const auto& head:heads) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.ban_disintegration=false;
        auto& memory=engine.body;
        installUnary(engine,head=="(in2[u_14,1,2])" ? "(in2[1,u_w,2])" : "(in2[1,2,u_11])",head);
        const std::string marked="(in2[u_14,marker,u_13])";
        const auto key=gl::mintTemplateKey(((memory).templateInterner),((memory).nameMap),marked,"main");
        gl::Instruction instruction;
        instruction.data.push_back(gl::LogicalEntity("atomic",{},marked,3));instruction.markedGoal=marked;
        gl::IntegrationEntry entry;entry.instruction=gl::encodeInstruction(instruction,((memory).valueInterner));
        ((((memory).overallHashMemory)).admissionMapIntegration).assignRun(key,{entry});
        const int countBefore=((((memory).overallHashMemory)).admissionMap).count();
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        ASSERT_EQ(((((memory).overallHashMemory)).admissionMap).count(),countBefore);
        int64_t algebra=0;
        const bool found=gl::lookupTemplateKey(((memory).templateInterner),((memory).nameMap),
            gl::StrSpan("(in2[14,marker,11])"),gl::StrSpan("main"),algebra);
        ASSERT_TRUE(!found || ((((memory).overallHashMemory)).admissionMap).lookup(algebra)==0);
    }
}

TEST(unary_composition, composed_rule_history_ships_without_a_statement_delta) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine);
    engine.parameters.trackHistory=true;
    const auto first=installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])");
    const auto second=installUnary(engine,"(in2[1,2,u_12])","(in2[1,2,u_13])");
    const int before=((engine.body).intLocalEncodedStatementsDelta).size();
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_EQ(((engine.body).intLocalEncodedStatementsDelta).size(),before);
    const auto rows=gl::decodeMailOutOrigins(((engine.body).mailOut),((engine.body).mailOutInterner));
    bool found=false;
    for(const auto& row:rows) {
        if(row.first.original!="(>[1,2](in2[1,2,u_11])(in2[1,2,u_13]))")continue;
        ASSERT_EQ(row.first.validityName,std::string("main"));
        for(const auto& origin:row.second) {
            if(origin.first!="implication composition")continue;
            ASSERT_EQ(origin.second.size(),size_t(2));
            ASSERT_EQ(origin.second[0].original,first);
            ASSERT_EQ(origin.second[1].original,second);
            ASSERT_EQ(origin.second[0].validityName,std::string("main"));
            ASSERT_EQ(origin.second[1].validityName,std::string("main"));
            found=true;
        }
    }
    ASSERT_TRUE(found);
}

TEST(unary_composition, canonical_source_reinstallation_retires_old_derived_rules) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    addIntegrationDemand(engine,"c");
    const auto original=installUnary(engine,"(in2[1,2,u_z])","(in2[1,2,u_b])");
    installUnary(engine,"(in2[1,2,u_b])","(in2[1,2,u_c])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_z])","(in2[1,2,u_c])"));
    gl::LbArena arena(&gl::staticMemory());
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::ColdHashSet<gl::BytesKeyStore> visited(&arena,&dirty);
    engine.hashRuleInstaller.removeRuleFromHashMemory(engine.body,gl::JoinRuleStore::kPoolAll,
        gl::StrSpan(original),gl::StrSpan("main"),visited);
    engine.hashRuleInstaller.finishRuleRemovals(engine.body,arena);
    installUnary(engine,"(in2[1,2,u_a])","(in2[1,2,u_b])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_z])","(in2[1,2,u_c])"));
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_a])","(in2[1,2,u_c])"));
}

TEST(unary_composition, admission_transfer_rejects_sibling_scopes) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    engine.parameters.ban_disintegration=false;
    auto& memory=engine.body;
    const auto left=((memory).nameMap).encodePush(gl::NameMap::MAIN_ID,"left");
    const auto right=((memory).nameMap).encodePush(gl::NameMap::MAIN_ID,"right");
    const std::string leftScope=((memory).nameMap).decode(left),rightScope=((memory).nameMap).decode(right);
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_13])",leftScope);
    const std::string marked="(in2[u_14,marker,u_13])";
    const auto key=gl::mintTemplateKey(((memory).templateInterner),((memory).nameMap),marked,rightScope);
    gl::Instruction instruction;
    instruction.data.push_back(gl::LogicalEntity("atomic",{},marked,3));instruction.markedGoal=marked;
    gl::IntegrationEntry entry;entry.instruction=gl::encodeInstruction(instruction,((memory).valueInterner));
    ((((memory).overallHashMemory)).admissionMapIntegration).assignRun(key,{entry});
    const int before=((((memory).overallHashMemory)).admissionMap).count();
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    ASSERT_EQ(((((memory).overallHashMemory)).admissionMap).count(),before);
}

TEST(unary_composition, demand_gates_equality_copy_and_preserves_instruction) {
    for(bool demandFirst:{false,true})for(bool reversed:{false,true}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.ban_disintegration=false;
        engine.parameters.trackHistory=true;
        auto& memory=engine.body;
        int64_t key=0;
        if(demandFirst)key=addIntegrationDemand(engine);
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        ASSERT_TRUE(((memory).sameIterationInternalMail).statements_.empty());
        installChain(engine,{reversed?"(=[u_12,1])":"(=[1,u_12])","(=[2,u_10])"},"(in2[2,1,u_13])");
        if(!demandFirst) {
            engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
            ASSERT_TRUE(((memory).sameIterationInternalMail).statements_.empty());
            key=addIntegrationDemand(engine);
        }
        const auto before=((((memory).overallHashMemory)).admissionMapIntegration).recordsAt(
            ((((memory).overallHashMemory)).admissionMapIntegration).lookup(key));
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        ASSERT_EQ(((memory).sameIterationInternalMail).statements_.count(),1);
        const auto copies=gl::decodeInternalMailStatements(((memory).sameIterationInternalMail),((memory).nameMap));
        ASSERT_EQ(copies[0].first.original,std::string("(=[12,12_copy])"));
        ASSERT_EQ(copies[0].first.validityName,std::string("main"));
        const auto origins=gl::makeHeapMail(((memory).sameIterationInternalMail),((memory).nameMap),((memory).originInterner));
        ASSERT_EQ(((origins).exprOriginMap).size(),size_t(1));
        ASSERT_EQ(((origins).exprOriginMap).begin()->second.begin()->first,std::string("variable copy"));
        ASSERT_TRUE(((origins).exprOriginMap).begin()->second.begin()->second.empty());
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        ASSERT_EQ(((memory).sameIterationInternalMail).statements_.count(),1);
        const auto after=((((memory).overallHashMemory)).admissionMapIntegration).recordsAt(
            ((((memory).overallHashMemory)).admissionMapIntegration).lookup(key));
        ASSERT_EQ(before.size(),after.size());
        ASSERT_TRUE(gl::Codec<gl::IntegrationEntry>::serialize(before[0])==gl::Codec<gl::IntegrationEntry>::serialize(after[0]));
    }
}

// In a join batch the demand that requests the alias above requests
// nothing, and the instruction stays as it was: the join binds two variables
// to one name (D-863).
TEST(unary_composition, in_a_join_batch_a_demand_requests_no_equality_copy) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    engine.parameters.ban_disintegration=false;
    engine.parameters.trackHistory=true;
    engine.parameters.inference_engine=gl::InferenceEngine::join;
    auto& memory=engine.body;
    const int64_t key=addIntegrationDemand(engine);
    installChain(engine,{"(=[1,u_12])","(=[2,u_10])"},"(in2[2,1,u_13])");
    const auto before=((((memory).overallHashMemory)).admissionMapIntegration).recordsAt(
        ((((memory).overallHashMemory)).admissionMapIntegration).lookup(key));
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    ASSERT_TRUE(((memory).sameIterationInternalMail).statements_.empty());
    ASSERT_EQ(((memory).nameMap).lookup(std::string("(=[12,12_copy])")),0);
    const auto after=((((memory).overallHashMemory)).admissionMapIntegration).recordsAt(
        ((((memory).overallHashMemory)).admissionMapIntegration).lookup(key));
    ASSERT_EQ(before.size(),after.size());
    ASSERT_TRUE(gl::Codec<gl::IntegrationEntry>::serialize(before[0])==gl::Codec<gl::IntegrationEntry>::serialize(after[0]));
}

TEST(unary_composition, copy_requires_positive_marker_equality_and_exact_head_demand) {
    for(const auto& equality:{"!(=[1,u_12])","(=[2,u_10])","(=[u_12,u_10])","(=[3,u_12])","(=[1,3])"}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.ban_disintegration=false;
        addIntegrationDemand(engine);
        installChain(engine,{equality,"(in2[2,1,u_11])"},"(in2[2,1,u_13])");
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(engine.body);
        ASSERT_TRUE(((engine.body).sameIterationInternalMail).statements_.empty());
    }
    for(const auto& head:{"!(in2[2,1,u_13])","(in2[2,1,u_15])","(in2[2,2,u_13])"}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.ban_disintegration=false;
        addIntegrationDemand(engine);
        installChain(engine,{"(=[1,u_12])","(=[2,u_10])"},head);
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(engine.body);
        ASSERT_TRUE(((engine.body).sameIterationInternalMail).statements_.empty());
    }
}

TEST(unary_composition, equality_copy_reuses_visible_alias_and_respects_scope) {
    for(bool sibling:{false,true})for(bool existing:{false,true}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.ban_disintegration=false;
        auto& memory=engine.body;
        const auto left=((memory).nameMap).encodePush(gl::NameMap::MAIN_ID,"left");
        const auto target=((memory).nameMap).encodePush(sibling?gl::NameMap::MAIN_ID:left,"right");
        const std::string sourceScope=((memory).nameMap).decode(left),targetScope=((memory).nameMap).decode(target);
        if(existing) {
            const int levels[]={0};
            engine.statementMemory.addExprToMemoryBlock(gl::StrSpan("(=[12,15])",10),memory,0,0,levels,1,
                gl::TransientOrigin{true,gl::OriginTag::taskFormulation,nullptr,0},-1,-1,gl::StrSpan(sourceScope),false);
        }
        addIntegrationDemand(engine,"13",targetScope);
        installChain(engine,{"(=[1,u_12])","(=[2,u_10])"},"(in2[2,1,u_13])",sourceScope);
        engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
        ASSERT_EQ(((memory).sameIterationInternalMail).statements_.count(),(!sibling && !existing)?1:0);
        if(!sibling && !existing) {
            const auto copies=gl::decodeInternalMailStatements(((memory).sameIterationInternalMail),((memory).nameMap));
            ASSERT_EQ(copies[0].first.validityName,targetScope);
        }
    }
}

TEST(unary_composition, copied_value_fires_only_with_the_other_endpoint_premise) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    engine.parameters.ban_disintegration=false;
    auto& memory=engine.body;
    addIntegrationDemand(engine);
    installChain(engine,{"(=[1,u_12])","(=[2,u_10])"},"(in2[2,1,u_13])");
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(memory);
    engine.logicBlockOperations.standardProcessing(memory,nullptr,((memory).sameIterationInternalMail),((memory).nextIterationInternalMail),-1);
    ASSERT_TRUE(gl::lookupStatementFlags(((memory).intKnownStatements),((memory).nameMap),
        gl::StrSpan("(=[12_copy,12])",15),gl::StrSpan("main",4))!=nullptr);
    for(bool endpoint:{false,true}) {
        if(endpoint) {
            const int levels[]={0};
            engine.statementMemory.addExprToMemoryBlock(gl::StrSpan("(=[14,10])",10),memory,0,0,levels,1,
                gl::TransientOrigin{true,gl::OriginTag::taskFormulation,nullptr,0},-1,-1,gl::StrSpan("main",4),false);
        }
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> doomLine{gl::kNoDoomLine};
        gl::JoinFiring join(engine.parameters,engine.ruleEvaluator,engine.canonicalizer,engine.requestGenerator);
        join.fireBlock(memory,0u,pages,doomLine);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        bool fired=false;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& record) {
            if(!record.isMarker && !record.isOrdis2Demand && record.rplExpr2.toStdString()=="(in2[14,12_copy,13])") {
                ASSERT_EQ(record.validityName.toStdString(),std::string("main"));
                ASSERT_EQ(record.originTag.toStdString(),std::string("implication"));
                fired=true;
            }
        });
        pages.freePages();
        ASSERT_EQ(fired,endpoint);
    }
}

TEST(unary_composition, goal_head_matching_follows_cnfe_conditions) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    ASSERT_TRUE(engine.unaryMemory.matchUnaryGoalHead(gl::StrSpan("(in2[u_14,2,u_13])"),gl::StrSpan("(in2[14,9,13])")));
    ASSERT_TRUE(engine.unaryMemory.matchUnaryGoalHead(gl::StrSpan("!(in2[2,u_9,u_13])"),gl::StrSpan("!(in2[14,9,13])")));
    for(const auto& head:std::vector<std::string>{"!(in2[u_14,2,u_13])","(in2[u_15,2,u_13])",
        "(in2[1,2,u_13])","(in2[u_14,u_9,u_13])","(in2[u_14,u_9,2])","(in2[u_14,2,2])",
        "(in3[u_14,2,u_13,u_1])","(in2[u_14,2])"})
        ASSERT_FALSE(engine.unaryMemory.matchUnaryGoalHead(gl::StrSpan(head),gl::StrSpan("(in2[14,9,13])")));
}

TEST(unary_composition, goal_enrollment_indexes_unary_consumers_once) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    installUnary(engine,"(in2[1,2,u_10])","(in2[u_14,2,u_13])");
    installChain(engine,{"(=[1,u_12])","(=[2,u_9])"},"(in2[u_14,2,u_13])");
    auto& store=((engine.body).lbMemory).unaryComposition;
    ASSERT_EQ(store.consumerGoals.lookup(1),0);
    ASSERT_EQ(store.premises.count(),0);
    const auto goal=registerGoal(engine,"(in2[14,9,13])");
    const auto other=registerGoal(engine,"(in2[15,9,13])");
    ASSERT_FALSE(engine.unaryMemory.indexUnaryCompositionGoal(engine.body,1,other));
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionGoal(engine.body,1,goal));
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionGoal(engine.body,1,goal));
    ASSERT_EQ(store.consumerGoals.runLen(store.consumerGoals.lookup(1)),1);
    ASSERT_EQ(store.premises.count(),1);
    ASSERT_EQ(store.premises.runLen(1),1);
    ASSERT_EQ(store.premises.valueAt(1,0),1);
    engine.unaryMemory.indexUnaryConsumerPremise(engine.body,1);
    ASSERT_EQ(store.premises.runLen(1),1);
    ASSERT_FALSE(engine.unaryMemory.indexUnaryCompositionGoal(engine.body,2,goal));
    ASSERT_EQ(store.consumerGoals.lookup(2),0);
    auto& names=((engine.body).nameMap);
    const std::string left=names.decode(names.encodePush(gl::NameMap::MAIN_ID,"left"));
    const std::string right=names.decode(names.encodePush(gl::NameMap::MAIN_ID,"right"));
    installUnary(engine,"(in2[1,2,u_11])","(in2[u_14,2,u_13])",right);
    const auto scoped=registerGoal(engine,"(in2[14,9,13])",left);
    ASSERT_FALSE(engine.unaryMemory.indexUnaryCompositionGoal(engine.body,3,scoped));
}

TEST(unary_composition, goal_enables_composition_and_cnfe_copy_in_either_order) {
    for(bool goalFirst:{false,true}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.ban_disintegration=false;
        if(goalFirst)depositGoal(engine,"(in2[14,9,13])");
        installChain(engine,{"(=[1,u_12])","(=[2,u_9])"},"(in2[1,2,u_10])");
        installUnary(engine,"(in2[1,2,u_10])","(in2[u_14,2,u_13])");
        engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
        if(!goalFirst) {
            ASSERT_FALSE(containsUnary(engine,"(=[1,u_12])\n(=[2,u_9])","(in2[u_14,2,u_13])"));
            ASSERT_FALSE(knownMain(engine,"(=[9,9_copy])") || knownMain(engine,"(=[9_copy,9])"));
            depositGoal(engine,"(in2[14,9,13])");
            engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
        }
        ASSERT_TRUE(containsUnary(engine,"(=[1,u_12])\n(=[2,u_9])","(in2[u_14,2,u_13])"));
        ASSERT_TRUE(knownMain(engine,"(=[9,9_copy])") || knownMain(engine,"(=[9_copy,9])"));
        const auto& hash=((engine.body).overallHashMemory);
        ASSERT_TRUE(((hash).goalScanChainMark)>0 && ((hash).goalScanChainMark)<=((hash).originals).count());
    }
}

TEST(unary_composition, closed_goal_stops_goal_composition) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    const auto goal=registerGoal(engine,"(in2[14,9,13])");
    installUnary(engine,"(in2[1,2,u_12])","(in2[u_14,2,u_13])");
    const auto& store=((engine.body).lbMemory).unaryComposition;
    ASSERT_TRUE(store.consumerGoals.lookup(1)!=0);
    ASSERT_TRUE(engine.unaryMemory.unaryCompositionGoalOpen(engine.body,1,gl::NameMap::MAIN_ID));
    ASSERT_FALSE(engine.unaryMemory.unaryCompositionGoalOpen(engine.body,2,gl::NameMap::MAIN_ID));
    auto& names=((engine.body).nameMap);
    const auto left=names.encodePush(gl::NameMap::MAIN_ID,"left");
    const auto right=names.encodePush(gl::NameMap::MAIN_ID,"right");
    const std::string leftName=names.decode(left);
    ((engine.body).intToBeProved).eraseSet(goal);
    ASSERT_FALSE(engine.unaryMemory.unaryCompositionGoalOpen(engine.body,1,gl::NameMap::MAIN_ID));
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_FALSE(containsUnary(engine,"(in2[1,2,u_11])","(in2[u_14,2,u_13])"));
    const auto scoped=registerGoal(engine,"(in2[14,9,13])",leftName);
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionGoal(engine.body,1,scoped));
    ASSERT_TRUE(engine.unaryMemory.unaryCompositionGoalOpen(engine.body,1,left));
    ASSERT_FALSE(engine.unaryMemory.unaryCompositionGoalOpen(engine.body,1,right));
}

TEST(unary_composition, returning_goal_wakes_its_consumers_again) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    installUnary(engine,"(in2[1,2,u_12])","(in2[u_14,2,u_13])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    auto& store=((engine.body).lbMemory).unaryComposition;
    ASSERT_EQ(store.consumerGoals.lookup(1),0);
    const auto goal=registerGoal(engine,"(in2[14,9,13])");
    engine.unaryMemory.wakeUnaryCompositionGoals(engine.body);
    ASSERT_EQ(store.pending.size(),1);
    ASSERT_EQ(store.pending[0],1);
    ASSERT_EQ(store.observedGoals.count(),1);
    ASSERT_TRUE(store.consumerGoals.lookup(1)!=0);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    engine.unaryMemory.wakeUnaryCompositionGoals(engine.body);
    ASSERT_TRUE(store.pending.empty());
    ((engine.body).intToBeProved).eraseSet(goal);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(store.observedGoals.empty());
    registerGoal(engine,"(in2[14,9,13])");
    engine.unaryMemory.wakeUnaryCompositionGoals(engine.body);
    ASSERT_EQ(store.pending.size(),1);
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    registerGoal(engine,"(in2[14,7,13])");
    installUnary(engine,"(in2[1,2,u_11])","(in2[1,2,u_12])");
    engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body, engine.body.sameIterationInternalMail);
    ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_11])","(in2[u_14,2,u_13])"));
}

namespace {
    // Opens an implication subproof below @p parent the way the integration
    // preparation does: prepared key at the parent, pushed scope.
    gl::NameId openSubproof(gl::tests::ProverFixture& engine, const std::string& payload,
        const std::string& parent="main") {
        auto& memory=engine.body;
        memory.integrationPrepared.mint(gl::mintTemplateKey(memory.templateInterner,memory.nameMap,payload,parent));
        return memory.nameMap.encodePush(memory.nameMap.encode(parent),payload);
    }

    // What the processing call's internal output mail holds for one compact:
    // whether it carries the statement and its compilation rows' citations.
    struct PublishedCompact { bool statement=false; std::vector<std::string> rows; };

    PublishedCompact publishedCompact(gl::tests::ProverFixture& engine, const std::string& compact,
        const std::string& scope="main") {
        auto& memory=engine.body;
        const gl::Mail mail=gl::makeHeapMail(memory.sameIterationInternalMail,memory.nameMap,memory.originInterner);
        PublishedCompact result;
        for(const auto& entry:mail.statements)
            result.statement=result.statement||(entry.first.original==compact&&entry.first.validityName==scope);
        for(const auto& entry:mail.exprOriginMap) {
            if(entry.first.original!=compact||entry.first.validityName!=scope)continue;
            for(const auto& row:entry.second) {
                std::string text=row.first;
                for(const auto& dependency:row.second)text+="|"+dependency.original+"@"+dependency.validityName;
                result.rows.push_back(text);
            }
        }
        return result;
    }

    // Composes (in2[1,2,u_13]) -> (in[2,u_1]), the rule form of the compact
    // (implication1[13,1]) (Peano: in2[1,2,u_1] -> in[2,u_2]), at @p scope;
    // the open goal (in[7,1]) at main admits the composition.
    void composeImplicationOne(gl::tests::ProverFixture& engine, const std::string& scope="main") {
        registerGoal(engine,"(in[7,1])");
        installUnary(engine,"(in2[1,2,u_14])","(in[2,u_1])",scope);
        installUnary(engine,"(in2[1,2,u_13])","(in2[1,2,u_14])",scope);
        engine.unaryIntegrationProcessor.drainUnaryComposition(engine.body,engine.body.sameIterationInternalMail);
        ASSERT_TRUE(containsUnary(engine,"(in2[1,2,u_13])","(in[2,u_1])",scope));
    }
}

// publishSubproofCompact — the composed implication is the rule form of an open
// implication subproof's compact, bare or goal-driven: the compact is published
// at the composition's scope with one compilation row citing the composition.
TEST(unary_composition, composed_implication_publishes_open_subproof_compact) {
    for(const std::string payload:{"(in[7,1])_subproof_(implication1[13,1])","(implication1[13,1])"}) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        openSubproof(engine,payload);
        composeImplicationOne(engine);
        const PublishedCompact published=publishedCompact(engine,"(implication1[13,1])");
        ASSERT_TRUE(published.statement);
        ASSERT_EQ(published.rows.size(),static_cast<std::size_t>(1));
        ASSERT_EQ(published.rows[0],std::string("compilation|(>[1,2](in2[1,2,u_13])(in[2,u_1]))@main"));
        bool recorded=false;
        for(const auto& [expression,origins]:gl::decodeOriginMapSorted(engine.body.exprOriginMap,engine.body.originInterner))
            for(const auto& row:origins)
                recorded=recorded||(expression.first=="(implication1[13,1])"&&expression.second=="main"
                    &&row.first=="compilation"&&row.second.size()==1
                    &&row.second[0].original=="(>[1,2](in2[1,2,u_13])(in[2,u_1]))");
        ASSERT_TRUE(recorded);
    }
}

// publishSubproofCompact — nothing is published without an open subproof of
// that compact: no subproof, another implication's subproof, a prepared
// template without a scope, a subproof queued for the wipe, or a subproof
// whose parent lies above the composition's scope.
TEST(unary_composition, composed_implication_without_open_subproof_publishes_nothing) {
    for(int variant=0;variant<5;++variant) {
        gl::tests::ProverFixture engine(std::string("Peano"));
        auto& memory=engine.body;
        std::string scope="main";
        if(variant==1)openSubproof(engine,"(in[7,1])_subproof_(implication0[13,1])");
        if(variant==2)memory.integrationPrepared.mint(gl::mintTemplateKey(memory.templateInterner,memory.nameMap,
            std::string("(implication1[13,1])"),std::string("main")));
        if(variant==3)memory.pendingWipeScopes.mint(openSubproof(engine,"(implication1[13,1])"));
        if(variant==4) {
            openSubproof(engine,"(implication1[13,1])");
            scope=memory.nameMap.decode(memory.nameMap.encodePush(gl::NameMap::MAIN_ID,"left"));
        }
        composeImplicationOne(engine,scope);
        const PublishedCompact published=publishedCompact(engine,"(implication1[13,1])",scope);
        ASSERT_FALSE(published.statement);
        ASSERT_TRUE(published.rows.empty());
        ASSERT_FALSE(publishedCompact(engine,"(implication1[13,1])").statement);
    }
}

// chainMayHaveSingleMarkerDemand / updateAdmissionMap early-out skips non-qualifying
// chains when !partOfRecursion && !weakHypothesisInstall while still firing when
// an operator premise leaves exactly one unbound argument, an unremaining u_ arg,
// or a bare argument inside a prefixed chain.
TEST(unary_composition, admission_map_early_out_respects_single_marker_demands) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    const std::string sNonOp = "(in[1,2])";
    const std::string s1 = "1", s2 = "2", s4 = "4", s9 = "9", s10 = "10";
    const gl::StrSpan keyNonOp[1] = { gl::StrSpan(sNonOp) };
    const gl::StrSpan rem1[1] = { gl::StrSpan(s1) };
    ASSERT_FALSE(engine.admissionMemory.chainMayHaveSingleMarkerDemand(keyNonOp, 1, rem1, 1));

    const std::string sThreeUnbound = "(in3[1,2,3,4])";
    const gl::StrSpan keyThreeUnbound[1] = { gl::StrSpan(sThreeUnbound) };
    const gl::StrSpan rem4[1] = { gl::StrSpan(s4) };
    ASSERT_FALSE(engine.admissionMemory.chainMayHaveSingleMarkerDemand(keyThreeUnbound, 1, rem4, 1));

    const gl::StrSpan rem124[3] = { gl::StrSpan(s1), gl::StrSpan(s2), gl::StrSpan(s4) };
    ASSERT_TRUE(engine.admissionMemory.chainMayHaveSingleMarkerDemand(keyThreeUnbound, 1, rem124, 3));

    const std::string sFixedU = "(in3[u_7,1,2,4])";
    const gl::StrSpan keyFixedU[1] = { gl::StrSpan(sFixedU) };
    ASSERT_TRUE(engine.admissionMemory.chainMayHaveSingleMarkerDemand(keyFixedU, 1, rem124, 3));

    const std::string sPrefixedBare = "(in3[1,u_9,u_9,u_4])";
    const gl::StrSpan keyPrefixedBare[1] = { gl::StrSpan(sPrefixedBare) };
    const gl::StrSpan rem14910[4] = { gl::StrSpan(s1), gl::StrSpan(s10), gl::StrSpan(s4), gl::StrSpan(s9) };
    ASSERT_TRUE(engine.admissionMemory.chainMayHaveSingleMarkerDemand(keyPrefixedBare, 1, rem14910, 4));

    engine.admissionMemory.updateAdmissionMap(engine.body, keyNonOp, 1, rem1, 1,
        engine.parameters.maxIterationNumberVariable,
        engine.parameters.standardMaxSecondaryNumber, 0, gl::StrSpan("main", 4));
    ASSERT_TRUE(engine.body.overallHashMemory.admissionMap.empty());
}

// extractImplicationTailHeadSpan matches ce::disintegrateImplicationSpans on
// flat-head rules, falls back cleanly on nested heads, and citesHead Bloom rejects misses.
TEST(unary_composition, tail_head_extractor_and_cites_head_bloom) {
    for (const std::string& ruleText : {
        std::string("(>[1,2](in[1,2])(in[2,1]))"),
        std::string("(>[1,2](in[1,2])(>[3](in[3,1])!(in[3,2])))"),
        std::string("(>[1,2](in[1,2])(exists0[1,2]))")
    }) {
        const gl::StrSpan rule(ruleText);
        gl::StrSpan fastHead, slowHead;
        ASSERT_TRUE(gl::extractImplicationTailHeadSpan(rule, fastHead));
        ::ce::disintegrateImplicationSpans(rule, slowHead, [](gl::StrSpan, const gl::StrSpan*, int32_t) {});
        ASSERT_TRUE(gl::equalSpans(fastHead, slowHead));
    }
    const std::string nestedStr = "(>[1,2](in[1,2])(or0[(in[1,2]),(in[2,1])]))";
    const std::string atomStr = "(in[1,2])";
    gl::StrSpan nestedHead;
    ASSERT_FALSE(gl::extractImplicationTailHeadSpan(gl::StrSpan(nestedStr), nestedHead));
    ASSERT_FALSE(gl::extractImplicationTailHeadSpan(gl::StrSpan(atomStr), nestedHead));

    gl::tests::ProverFixture engine(std::string("Peano"));
    const std::string negOrStr = "(>[1,2](in[1,2])!(or0[1,2]))";
    ASSERT_FALSE(gl::hasPositiveOrHead(gl::StrSpan(negOrStr), engine.definitions));

    auto& registry = gl::DemandBuiltRuleRegistry::instance();
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::DemandBuiltRule rule;
    rule.kind = gl::DemandBuiltKind::DefinedWitness;
    const char* raw = "(>[1](in[1,1])(witness0[1]))";
    std::memcpy(rule.text, raw, std::strlen(raw));
    rule.textLength = static_cast<int32_t>(std::strlen(raw));
    rule.head = { 14, 12 };
    rule.boundCount = 1;
    rule.bound[0] = { 3, 1 };
    rule.fixedValue[0] = { 0, 0 };
    ASSERT_TRUE(registry.add(rule));
    const std::string nonWitness = "(in[1,2])";
    const std::string witnessPrem = "(witness0[x])";
    ASSERT_FALSE(registry.citesHead(gl::StrSpan(nonWitness)));
    ASSERT_TRUE(registry.citesHead(gl::StrSpan(witnessPrem)));
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
}

// transferUnaryIntegrationDemands skips multi-premise rules incrementally and
// advances transferRuleCount linearly without rescanning old rules.
TEST(unary_composition, transfer_demands_incremental_skips_non_unary_rules) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    engine.parameters.inference_engine = gl::InferenceEngine::join;
    auto& body = engine.body;
    addIntegrationDemand(engine);
    registerGoal(engine, "(in[7,1])");
    installUnary(engine, "(in[1,2])", "(in[2,1])");
    auto& uc = body.lbMemory.unaryComposition;
    const int32_t prevCount = uc.ruleInfo.size();
    {
        gl::UnaryRuleInfo extra = uc.ruleInfo[0];
        extra.premiseCount = 2;
        uc.ruleInfo.push_back(extra);
    }
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(body);
    ASSERT_EQ(uc.transferRuleCount, prevCount + 1);
    {
        gl::UnaryRuleInfo extra2 = uc.ruleInfo[0];
        extra2.premiseCount = 2;
        uc.ruleInfo.push_back(extra2);
        const int32_t syntheticKey[4] = { 1, 1, 999999, 0 };
        uc.rules.mint(gl::StrSpan(reinterpret_cast<const char*>(syntheticKey), sizeof(syntheticKey)));
    }
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(body);
    ASSERT_EQ(uc.transferRuleCount, prevCount + 2);
}

TEST(unary_composition, exp19_unary_helpers_and_store_reset_contract) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    auto& body = engine.body;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId childA = body.nameMap.encodePush(mainId, gl::StrSpan("scope_a"));
    const gl::NameId childB = body.nameMap.encodePush(mainId, gl::StrSpan("scope_b"));
    const gl::NameId childC = body.nameMap.encodePush(mainId, gl::StrSpan("scope_c"));
    auto& gArena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope gFrame(gArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gArena, &dirty);

    // 1. unaryConsumerHasOpenEntry positive, negative, multi-entry, and phase-3 exclusion coverage.
    const int levels[] = { 0 };
    engine.unaryMemory.rememberUnaryImplicationPrecomputed(body,
        gl::StrSpan("(in[1,2])"), 1, gl::StrSpan("(in2[1,2,u_13])"),
        gl::StrSpan("in2"), 6, gl::StrSpan("in"),
        gl::StrSpan("proof_shared"), gl::StrSpan("parent_shared"),
        gl::StrSpan("main"), levels, 1, /*local=*/false, /*sharedArrival=*/true);
    auto& store = body.lbMemory.unaryComposition;
    ASSERT_EQ(store.ruleInfo.size(), 1);
    ASSERT_TRUE((store.ruleInfo[0].local & gl::UnaryRuleInfo::kSharedOnly) != 0);
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, mainId, false));
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, mainId, true));

    const int64_t demandA = addIntegrationDemand(engine, "13", body.nameMap.decode(childA));
    const int64_t demandB = addIntegrationDemand(engine, "13", body.nameMap.decode(childB));
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionDemand(body, 1, demandA));
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionDemand(body, 1, demandB));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, mainId, false));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childA, false));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childB, false));
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childC, false));

    // Ignore childA (and then childB) so at least one run requires scanning past a suppressed entry 0.
    ignoredRoots.mint(childA);
    body.phase3IgnoredOrRoots = &ignoredRoots;
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childA, false));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, mainId, false));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childB, false));
    ignoredRoots.resetToFresh();
    ignoredRoots.mint(childB);
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childB, false));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, mainId, false));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childA, false));
    body.phase3IgnoredOrRoots = nullptr;
    body.overallHashMemory.admissionMapIntegration.resetToFresh();
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, mainId, false));

    // Descendant composition scope matching an ancestor (mainId) demand.
    const int64_t demandMain = addIntegrationDemand(engine, "13", "main");
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionDemand(body, 1, demandMain));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childA, false));
    ignoredRoots.resetToFresh();
    ignoredRoots.mint(childA);
    body.phase3IgnoredOrRoots = &ignoredRoots;
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childA, false));
    body.phase3IgnoredOrRoots = nullptr;
    body.overallHashMemory.admissionMapIntegration.resetToFresh();
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 1, childA, false));

    engine.unaryMemory.rememberUnaryImplicationPrecomputed(body,
        gl::StrSpan("(in[1,2])"), 1, gl::StrSpan("(in2[u_14,1,u_13])"),
        gl::StrSpan("in2"), 6, gl::StrSpan("in"),
        gl::StrSpan("proof_goal"), gl::StrSpan("parent_goal"),
        gl::StrSpan("main"), levels, 1, /*local=*/false, /*sharedArrival=*/true);
    ASSERT_EQ(store.ruleInfo.size(), 2);

    const int64_t goalA = registerGoal(engine, "(in2[14,9,13])", body.nameMap.decode(childA));
    const int64_t goalB = registerGoal(engine, "(in2[14,9,13])", body.nameMap.decode(childB));
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionGoal(body, 2, goalA));
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionGoal(body, 2, goalB));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, mainId, true));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childA, true));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childB, true));
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childC, true));

    ignoredRoots.resetToFresh();
    ignoredRoots.mint(childA);
    body.phase3IgnoredOrRoots = &ignoredRoots;
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childA, true));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, mainId, true));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childB, true));
    ignoredRoots.resetToFresh();
    ignoredRoots.mint(childB);
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childB, true));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, mainId, true));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childA, true));
    body.phase3IgnoredOrRoots = nullptr;
    body.intToBeProved.resetToFresh();
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childB, true));

    const int64_t goalMain = registerGoal(engine, "(in2[14,9,13])", "main");
    ASSERT_TRUE(engine.unaryMemory.indexUnaryCompositionGoal(body, 2, goalMain));
    ASSERT_TRUE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childA, true));
    ignoredRoots.resetToFresh();
    ignoredRoots.mint(childA);
    body.phase3IgnoredOrRoots = &ignoredRoots;
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childA, true));
    body.phase3IgnoredOrRoots = nullptr;
    body.intToBeProved.resetToFresh();
    ignoredRoots.release();
    ASSERT_FALSE(gl::UnaryRuleMemory::unaryConsumerHasOpenEntry(body, 2, childA, true));

    // 2. rememberUnaryImplicationPrecomputed promotes flags without downgrading and skips consumers when premiseCount > 1.
    engine.unaryMemory.rememberUnaryImplicationPrecomputed(body,
        gl::StrSpan("(in[1,2])"), 1, gl::StrSpan("(in2[1,2,u_13])"),
        gl::StrSpan("in2"), 6, gl::StrSpan("in"),
        gl::StrSpan("proof_shared"), gl::StrSpan("parent_shared"),
        gl::StrSpan("main"), levels, 1, /*local=*/true, /*sharedArrival=*/false);
    ASSERT_EQ(store.ruleInfo.size(), 2);
    ASSERT_TRUE((store.ruleInfo[0].local & gl::UnaryRuleInfo::kLocal) != 0);
    ASSERT_EQ((store.ruleInfo[0].local & gl::UnaryRuleInfo::kSharedOnly), 0u);
    ASSERT_TRUE((store.sourceInfo[0].local & gl::UnaryRuleInfo::kLocal) != 0);
    ASSERT_EQ((store.sourceInfo[0].local & gl::UnaryRuleInfo::kSharedOnly), 0u);

    engine.unaryMemory.rememberUnaryImplicationPrecomputed(body,
        gl::StrSpan("(in[1,2])"), 1, gl::StrSpan("(in2[1,2,u_13])"),
        gl::StrSpan("in2"), 6, gl::StrSpan("in"),
        gl::StrSpan("proof_shared"), gl::StrSpan("parent_shared"),
        gl::StrSpan("main"), levels, 1, /*local=*/false, /*sharedArrival=*/true);
    ASSERT_TRUE((store.ruleInfo[0].local & gl::UnaryRuleInfo::kLocal) != 0);
    ASSERT_EQ((store.ruleInfo[0].local & gl::UnaryRuleInfo::kSharedOnly), 0u);
    ASSERT_TRUE((store.sourceInfo[0].local & gl::UnaryRuleInfo::kLocal) != 0);
    ASSERT_EQ((store.sourceInfo[0].local & gl::UnaryRuleInfo::kSharedOnly), 0u);

    addIntegrationDemand(engine, "13", "main");
    registerGoal(engine, "(in2[14,9,13])", "main");
    engine.unaryMemory.rememberUnaryImplicationPrecomputed(body,
        gl::StrSpan("(in[1,2])\n(=[1,2])"), 2, gl::StrSpan("(in2[1,2,u_13])"),
        gl::StrSpan("in2"), 6, gl::StrSpan(""),
        gl::StrSpan("proof_multi"), gl::StrSpan("parent_multi"),
        gl::StrSpan("main"), levels, 1, /*local=*/true, /*sharedArrival=*/false);
    ASSERT_EQ(store.ruleInfo.size(), 3);
    ASSERT_NE(store.heads.lookup(gl::packInt32Pair(body.ruleInterner.lookup("in2"), 6)), 0);
    ASSERT_EQ(store.consumerDemands.lookup(3), 0);
    ASSERT_EQ(store.consumerGoals.lookup(3), 0);

    // 3. resetDerived clears all derived containers and stamps while preserving source roots and retired flags.
    store.generated.mint(11);
    store.admissionTransfers.mint(gl::StrSpan("transfer_seed"));
    store.observedDemands.mint(22);
    store.observedGoals.mint(33);
    store.sourceActive.setAt(0, 0);
    store.rebuild.push_back(1);
    store.demandsWoken = store.goalsWoken = store.transferWalked = store.rebuilding = true;
    store.walkedStoreSegment = 7;
    store.transferStoreSegment = 11;
    store.transferRuleCount = 4;
    store.transferDemandEpoch = 5u;
    store.transferRuleEpoch = 6u;
    store.wakeDemandEpoch = 8u;
    store.wakeGoalEpoch = 9u;
    store.wakeDemandCount = 3;
    store.wakeGoalCount = 2;
    store.resetDerived();
    ASSERT_EQ(store.sources.count(), 3);
    ASSERT_EQ(store.sourceInfo.size(), 3);
    ASSERT_EQ(store.sourceActive.size(), 3);
    ASSERT_EQ(store.sourceActive[0], 0u);
    ASSERT_EQ(store.sourceActive[1], 1u);
    ASSERT_EQ(store.rules.count(), 0);
    ASSERT_EQ(store.ruleInfo.size(), 0);
    ASSERT_EQ(store.pending.size(), 0);
    ASSERT_EQ(store.generated.count(), 0);
    ASSERT_EQ(store.heads.count(), 0);
    ASSERT_EQ(store.premises.count(), 0);
    ASSERT_EQ(store.rebuild.size(), 0);
    ASSERT_EQ(store.admissionTransfers.count(), 0);
    ASSERT_EQ(store.consumerDemands.count(), 0);
    ASSERT_EQ(store.observedDemands.count(), 0);
    ASSERT_EQ(store.consumerGoals.count(), 0);
    ASSERT_EQ(store.observedGoals.count(), 0);
    ASSERT_FALSE(store.rebuilding || store.transferWalked || store.demandsWoken || store.goalsWoken);
    ASSERT_EQ(store.walkedStoreSegment, 0);
    ASSERT_EQ(store.transferStoreSegment, 0);
    ASSERT_EQ(store.transferRuleCount, 0);
    ASSERT_EQ(store.transferDemandEpoch, 0u);
    ASSERT_EQ(store.transferRuleEpoch, 0u);
    ASSERT_EQ(store.wakeDemandEpoch, 0u);
    ASSERT_EQ(store.wakeGoalEpoch, 0u);
    ASSERT_EQ(store.wakeDemandCount, -1);
    ASSERT_EQ(store.wakeGoalCount, -1);
}

// `transferUnaryIntegrationDemands` suppresses anchor-constant copy deposits
// at `main` on shared premise blocks, while allowing non-anchor copies at
// `main`, anchor copies at non-`main` scopes, and anchor copies on leaf blocks
// (D-1204).
TEST(unary_composition, shared_premise_block_suppresses_main_anchor_copy) {
    gl::tests::ProverFixture engine(std::string("FTA"));
    engine.parameters.ban_disintegration = false;
    engine.parameters.trackHistory = true;
    const std::string c1 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(preorder[1,4,2,9])))";
    const std::string c2 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "(>[10](preorder[1,4,6,9])(preorder[1,4,2,10]))))";
    engine.proofGridBuilder.addTheoremsToMemory({ c1, c2 }, engine.body, 0, engine.globalDependencies);

    gl::Memory* anchorLB = engine.simpleMapStore.findChild(&engine.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* typingLB = engine.simpleMapStore.findChild(anchorLB, "(in[9,1])");
    ASSERT_TRUE(typingLB != nullptr);
    gl::Memory* descLB = engine.simpleMapStore.findChild(typingLB, "(preorder[1,4,6,9])");
    ASSERT_TRUE(descLB != nullptr);
    ASSERT_TRUE(typingLB->sharedPremiseBlock);
    ASSERT_FALSE(descLB->sharedPremiseBlock);

    const auto addDemandOn = [&](gl::Memory& target, const std::string& graph, const std::string& scope) {
        const std::string marked = "(in2[u_14,marker,u_" + graph + "])";
        const auto key = gl::mintTemplateKey(target.templateInterner, target.nameMap, marked, scope);
        gl::Instruction instruction;
        instruction.data.push_back(gl::LogicalEntity("atomic", {}, marked, 3));
        instruction.markedGoal = marked;
        gl::IntegrationEntry entry;
        entry.instruction = gl::encodeInstruction(instruction, target.valueInterner);
        target.overallHashMemory.admissionMapIntegration.assignRun(key, { entry });
    };
    const auto installChainOn = [&](gl::Memory& target, const std::vector<std::string>& premises,
            const std::string& head, const std::string& scope) {
        const std::string proof = gl::ImplicationBuilder::reconstructImplicationFullBind(premises, head);
        auto& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        gl::StrSpan chain[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS],
            remaining[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS], installedHead;
        int chainCount = 0, remainingCount = 0;
        engine.hashRuleInstaller.decomposeImplicationForInstall(
            gl::StrSpan(proof), arena, chain, chainCount, installedHead, remaining, remainingCount);
        engine.hashRuleInstaller.addToHashMemory(chain, chainCount, installedHead, remaining, remainingCount,
            target, gl::JoinRuleStore::kPoolAll, nullptr, 0,
            gl::StrSpan(proof), engine.parameters.maxIterationNumberVariable,
            engine.parameters.standardMaxSecondaryNumber, false, engine.parameters.minNumOperatorsKey,
            gl::StrSpan("implication", 11), true, gl::StrSpan(proof), gl::StrSpan(scope));
    };
    const auto hasInternalMailCopy = [](gl::Memory& target, const char* expr, const std::string& scopeName) {
        const auto rows = gl::decodeInternalMailStatements(target.sameIterationInternalMail, target.nameMap);
        for (const auto& row : rows) {
            if (row.first.original == expr && row.first.validityName == scopeName) return true;
        }
        return false;
    };

    // 1. Shared premise block at `main` with anchor constant `2`: suppressed.
    ASSERT_EQ(typingLB->nameMap.lookup(std::string("(=[2,2_copy])")), 0);
    const int32_t transfersBefore = typingLB->lbMemory.unaryComposition.admissionTransfers.count();
    addDemandOn(*typingLB, "13", "main");
    installChainOn(*typingLB, { "(=[1,u_2])", "(=[3,u_10])" }, "(in2[3,1,u_13])", "main");
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(*typingLB);
    ASSERT_TRUE(typingLB->lbMemory.unaryComposition.admissionTransfers.count() > transfersBefore);
    ASSERT_FALSE(hasInternalMailCopy(*typingLB, "(=[2,2_copy])", "main"));

    // 2. Shared premise block at `main` with non-anchor `12`: allowed.
    addDemandOn(*typingLB, "15", "main");
    installChainOn(*typingLB, { "(=[1,u_12])", "(=[3,u_10])" }, "(in2[3,1,u_15])", "main");
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(*typingLB);
    ASSERT_TRUE(hasInternalMailCopy(*typingLB, "(=[12,12_copy])", "main"));

    // 3. Shared premise block at a non-`main` scope with anchor `2`: allowed.
    const gl::NameId subScope = typingLB->nameMap.encodePush(
        gl::NameMap::MAIN_ID, gl::StrSpan("test_case", 9));
    engine.canonicalizer.initializeCanonicalScope(*typingLB, subScope);
    const std::string subScopeName = typingLB->nameMap.decode(subScope);
    addDemandOn(*typingLB, "17", subScopeName);
    installChainOn(*typingLB, { "(=[1,u_2])", "(=[3,u_10])" }, "(in2[3,1,u_17])", subScopeName);
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(*typingLB);
    ASSERT_TRUE(hasInternalMailCopy(*typingLB, "(=[2,2_copy])", subScopeName));

    // 4. Leaf block at `main` with anchor `2`: allowed.
    addDemandOn(*descLB, "13", "main");
    installChainOn(*descLB, { "(=[1,u_2])", "(=[3,u_10])" }, "(in2[3,1,u_13])", "main");
    engine.unaryIntegrationProcessor.transferUnaryIntegrationDemands(*descLB);
    ASSERT_TRUE(hasInternalMailCopy(*descLB, "(=[2,2_copy])", "main"));
}
