#include "artifact/binder.h"
#include "artifact/reader.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include <cstdlib>
#include <iostream>
#include <string>

int main() {
    const char* path=std::getenv("NINFER_QWEN38_PQ2_ARTIFACT");
    if(!path || !*path) {std::cout<<"SKIP: select a real Bonsai PQ2 ternary artifact\n";return 77;}
    using namespace ninfer;
    namespace target=targets::qwen3_6_27b::detail;
    try {
        artifact::Reader reader(path);
        if(reader.identity().model_id!="qwen3.8-27b" || reader.identity().weights_id!="pq2-ternary") {
            throw std::runtime_error("not the registered Bonsai PQ2 ternary identity");
        }
        {
            // The ternary identity is admitted only with the bonsai engine flag (the --bonsai
            // front-end switch); without it the gate rejects before any materialization.
            artifact::Binder binder(reader,2);
            bool rejected=false;std::string message;
            try {(void)target::bind_artifact(binder,target::WeightsProfile::Qwen38Pq2Ternary,{},2);}
            catch(const std::invalid_argument& e) {rejected=true;message=e.what();}
            if(!rejected || message.find("requires the --bonsai engine flag")==std::string::npos) {
                throw std::runtime_error("pq2-ternary without the bonsai flag was not rejected cleanly: "
                                         +message);
            }
        }
        for(const int tp:{1,2}) {
            artifact::Binder binder(reader,tp);
            const auto plan=target::bind_artifact(binder,target::WeightsProfile::Qwen38Pq2Ternary,{},
                                                  tp,1,false,true);
            if(plan.materialization.device_count!=static_cast<std::size_t>(tp)) {
                throw std::runtime_error("bonsai pq2 load plan device count mismatch");
            }
            std::cout<<"bonsai pq2 TP"<<tp<<" load plan OK; no GPU allocation\n";
        }
        {
            artifact::Binder binder(reader,4);
            bool rejected=false;
            try {(void)target::bind_artifact(binder,target::WeightsProfile::Qwen38Pq2Ternary,{},
                                             4,1,false,true);}
            catch(const std::invalid_argument&) {rejected=true;}
            if(!rejected) {throw std::runtime_error("unqualified bonsai pq2 TP4 width was admitted");}
        }
        std::cout<<"OK bonsai pq2 real artifact binding; no GPU allocation\n";
        return 0;
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}